from __future__ import annotations

import re
import typing as t

from sqlglot import exp, parser
from sqlglot.dialects.dialect import (
    DialectType,
    binary_from_function,
    build_formatted_time,
    build_json_extract_path,
    build_timestamp_trunc,
    parse_postgres_array_literal,
)
from sqlglot.helper import is_int, seq_get
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.parser import IsPredicatePrecedence, binary_range_parser
from sqlglot.tokens import TokenType

if t.TYPE_CHECKING:
    from sqlglot.dialects.dialect import Dialect


SIMPLE_INTERVAL_RE = re.compile(r"\s*(?:[+-]?\s*[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*[a-zA-Z]+\s*")


def _array_element_type(expressions: list[exp.Expr]) -> exp.DataType | None:
    # Resolve only types established by the source expression. PostgreSQL's unknown
    # literals become TEXT only when no known input type is present. This is type
    # resolution, not evaluation or folding of NULL values.
    numeric_types = (
        exp.DType.SMALLINT,
        exp.DType.INT,
        exp.DType.BIGINT,
        exp.DType.FLOAT,
        exp.DType.DOUBLE,
    )

    def resolve(expression: exp.Expr) -> exp.DataType | None:
        while isinstance(expression, exp.Paren):
            expression = expression.this
        if isinstance(expression, exp.Literal) and expression.is_string:
            return exp.DataType.build(exp.DType.UNKNOWN)
        if isinstance(expression, exp.ByteString) and not expression.args.get("is_bytes"):
            return exp.DataType.build(exp.DType.UNKNOWN)
        literal = expression.this if isinstance(expression, exp.Neg) else expression
        if literal.is_number and re.fullmatch(r"[0-9]+", literal.name):
            digits = literal.name.lstrip("0") or "0"
            # PostgreSQL promotes larger integer tokens to NUMERIC. Inspect the
            # token before int() so valid long inputs do not hit Python's limit.
            if len(digits) > 19:
                return exp.DataType.build(exp.DType.DECIMAL)
            value = int(digits) * (-1 if isinstance(expression, exp.Neg) else 1)
            if -(2**31) <= value < 2**31:
                return exp.DataType.build(exp.DType.INT)
            if -(2**63) <= value < 2**63:
                return exp.DataType.build(exp.DType.BIGINT)
            return exp.DataType.build(exp.DType.DECIMAL)
        if literal.is_number:
            return exp.DataType.build(exp.DType.DECIMAL)
        if isinstance(expression, exp.Cast):
            dtype = expression.to
            if dtype and dtype.is_type(*numeric_types, exp.DType.TEXT, exp.DType.BOOLEAN):
                return dtype.copy()
            if dtype and dtype.is_type(exp.DType.DECIMAL) and dtype.expressions:
                return dtype.copy()
        elif isinstance(expression, exp.Boolean):
            return exp.DataType.build(exp.DType.BOOLEAN)
        elif isinstance(expression, exp.Neg):
            dtype = resolve(expression.this)
            if dtype and dtype.is_type(exp.DType.FLOAT, exp.DType.DOUBLE):
                return dtype
            if dtype and dtype.is_type(exp.DType.DECIMAL):
                return exp.DataType.build(exp.DType.DECIMAL)
        elif isinstance(expression, exp.Array):
            dtype = expression.args.get("element_type")
            if dtype:
                return exp.DataType(this=exp.DType.ARRAY, expressions=[dtype.copy()], nested=True)
        elif isinstance(expression, exp.Subquery) and isinstance(expression.this, exp.Select):
            projections = expression.this.expressions
            if len(projections) == 1:
                dtype = resolve(projections[0].unalias())
                # A SELECT output resolves unknown literals before its enclosing ARRAY.
                if dtype and dtype.is_type(exp.DType.UNKNOWN):
                    return exp.DataType.build(exp.DType.TEXT)
                return dtype
        if (
            expression.is_leaf()
            and not isinstance(expression, exp.Func)
            and annotate_types(
                exp.Coalesce(this=expression.copy(), expressions=[exp.Literal.number(1)]),
                dialect="postgres",
            ).is_type(exp.DType.INT)
        ):
            return exp.DataType.build(exp.DType.UNKNOWN)
        return None

    def common(left: exp.DataType, right: exp.DataType) -> exp.DataType | None:
        if left == right:
            return left
        if right.is_type(exp.DType.UNKNOWN):
            return (
                exp.DataType.build(exp.DType.DECIMAL) if left.is_type(exp.DType.DECIMAL) else left
            )
        if left.is_type(exp.DType.UNKNOWN):
            return (
                exp.DataType.build(exp.DType.DECIMAL) if right.is_type(exp.DType.DECIMAL) else right
            )
        integer_numeric = (exp.DType.SMALLINT, exp.DType.INT, exp.DType.BIGINT, exp.DType.DECIMAL)
        if left.is_type(*integer_numeric) and right.is_type(*integer_numeric):
            if left.is_type(exp.DType.DECIMAL) or right.is_type(exp.DType.DECIMAL):
                return exp.DataType.build(exp.DType.DECIMAL)
        if left.is_type(*numeric_types) and right.is_type(*numeric_types):
            return max((left, right), key=lambda dtype: numeric_types.index(dtype.this))
        if left.is_type(exp.DType.ARRAY) and right.is_type(exp.DType.ARRAY):
            element = common(
                t.cast(exp.DataType, left.expressions[0]),
                t.cast(exp.DataType, right.expressions[0]),
            )
            if element:
                return exp.DataType(this=exp.DType.ARRAY, expressions=[element], nested=True)
        return None

    if not expressions:
        return None
    types = [resolve(expression) for expression in expressions]
    result: exp.DataType | None = types[0]
    if result is None:
        return None
    for dtype in types[1:]:
        if dtype is None:
            return None
        result = common(result, dtype)
        if result is None:
            return None
    return exp.DataType.build(exp.DType.TEXT) if result.is_type(exp.DType.UNKNOWN) else result


MAKE_INTERVAL_KWARGS = {
    "years": "year",
    "months": "month",
    "weeks": "week",
    "days": "day",
    "hours": "hour",
    "mins": "minute",
    "secs": "second",
}


def _build_make_interval(args: list) -> exp.MakeInterval:
    return exp.MakeInterval(
        **{
            MAKE_INTERVAL_KWARGS.get(value.this.name.lower(), key)
            if isinstance(value, exp.Kwarg)
            else key: value
            for key, value in zip(exp.MakeInterval.arg_types, args)
        }
    )


def _build_generate_series(args: list) -> exp.ExplodingGenerateSeries:
    # Normalize simple interval strings for transpilation, preserving other step expressions.
    step = seq_get(args, 2)
    if step is not None and step.is_string and SIMPLE_INTERVAL_RE.fullmatch(step.this):
        interval = exp.to_interval(step.this)
        interval.set("fraction_in_string", "." in interval.this.name or None)
        args[2] = interval

    return exp.ExplodingGenerateSeries.from_arg_list(args)


def _build_to_timestamp(args: list, dialect: Dialect) -> exp.UnixToTime | exp.StrToTime:
    # TO_TIMESTAMP accepts either a single double argument or (text, text)
    if len(args) == 1:
        # https://www.postgresql.org/docs/current/functions-datetime.html#FUNCTIONS-DATETIME-TABLE
        return exp.UnixToTime.from_arg_list(args)

    # https://www.postgresql.org/docs/current/functions-formatting.html
    return build_formatted_time(exp.StrToTime)(args, dialect)


def _build_regexp_replace(args: list, dialect: DialectType = None) -> exp.RegexpReplace:
    # The signature of REGEXP_REPLACE is:
    # regexp_replace(source, pattern, replacement [, start [, N ]] [, flags ])
    #
    # Any one of `start`, `N` and `flags` can be column references, meaning that
    # unless we can statically see that the last argument is a non-integer string
    # (eg. not '0'), then it's not possible to construct the correct AST
    regexp_replace = None
    if len(args) > 3:
        last = args[-1]
        if not is_int(last.name):
            if not last.type or last.is_type(exp.DType.UNKNOWN, exp.DType.NULL):
                from sqlglot.optimizer.annotate_types import annotate_types

                last = annotate_types(last, dialect=dialect)

            if last.is_type(*exp.DataType.TEXT_TYPES):
                regexp_replace = exp.RegexpReplace.from_arg_list(args[:-1])
                regexp_replace.set("modifiers", last)

    regexp_replace = regexp_replace or exp.RegexpReplace.from_arg_list(args)
    regexp_replace.set("single_replace", True)
    return regexp_replace


def _build_levenshtein_less_equal(args: list) -> exp.Levenshtein:
    # Postgres has two signatures for levenshtein_less_equal function, but in both cases
    # max_dist is the last argument
    # levenshtein_less_equal(source, target, ins_cost, del_cost, sub_cost, max_d)
    # levenshtein_less_equal(source, target, max_d)
    max_dist = args.pop()

    return exp.Levenshtein(
        this=seq_get(args, 0),
        expression=seq_get(args, 1),
        ins_cost=seq_get(args, 2),
        del_cost=seq_get(args, 3),
        sub_cost=seq_get(args, 4),
        max_dist=max_dist,
    )


class PostgresParser(parser.Parser):
    SUPPORTS_TABLE_QUERY = True

    IS_PREDICATE_PRECEDENCE = IsPredicatePrecedence.LOW

    ALTER_DROP_REQUIRES_COLUMN = False
    ALTER_TABLE_MIXED_ACTIONS = True
    ALTER_COLUMN_TYPE_REQUIRES_KEYWORD = True
    SUPPORTS_OMITTED_INTERVAL_SPAN_UNIT = True

    # The one-byte "char" type is distinct from CHAR, and it can only be referenced by
    # quoting it: https://www.postgresql.org/docs/current/datatype-character.html
    QUOTED_TYPES_TO_PRESERVE: t.ClassVar = {"char"}

    PROPERTY_PARSERS = {
        **{k: v for k, v in parser.Parser.PROPERTY_PARSERS.items() if k != "INPUT"},
        "SET": lambda self: self.expression(exp.SetConfigProperty(this=self._parse_set())),
        "TABLESPACE": lambda self: self.expression(
            exp.TableSpaceProperty(this=self._parse_id_var())
        ),
    }

    PLACEHOLDER_PARSERS = {
        **parser.Parser.PLACEHOLDER_PARSERS,
        TokenType.PLACEHOLDER: lambda self: self.expression(exp.Placeholder(jdbc=True)),
        TokenType.MOD: lambda self: self._parse_query_parameter(),
    }

    FUNCTIONS = {
        **parser.Parser.FUNCTIONS,
        "ARRAY_AGG": lambda args: exp.ArrayAgg(this=seq_get(args, 0), null_on_empty=True),
        "ARRAY_PREPEND": lambda args: exp.ArrayPrepend(
            this=seq_get(args, 1), expression=seq_get(args, 0)
        ),
        "BIT_AND": exp.BitwiseAndAgg.from_arg_list,
        "BIT_OR": exp.BitwiseOrAgg.from_arg_list,
        "BIT_XOR": exp.BitwiseXorAgg.from_arg_list,
        "BTRIM": exp.Trim.from_arg_list,
        "CARDINALITY": exp.ArraySize.from_arg_list,
        "COVAR_SAMP": lambda args: exp.CovarSamp(
            this=seq_get(args, 0),
            expression=seq_get(args, 1),
            null_on_insufficient_samples=True,
        ),
        "VERSION": exp.CurrentVersion.from_arg_list,
        "DATE_TRUNC": build_timestamp_trunc,
        "DIV": lambda args: exp.cast(binary_from_function(exp.IntDiv)(args), exp.DType.DECIMAL),
        "EVERY": exp.LogicalAnd.from_arg_list,
        "GENERATE_SERIES": _build_generate_series,
        "GET_BIT": lambda args: exp.Getbit(
            this=seq_get(args, 0), expression=seq_get(args, 1), zero_is_msb=True
        ),
        "JSON_EXTRACT_PATH": build_json_extract_path(exp.JSONExtract),
        "JSON_EXTRACT_PATH_TEXT": build_json_extract_path(exp.JSONExtractScalar),
        "LENGTH": lambda args: exp.Length(this=seq_get(args, 0), encoding=seq_get(args, 1)),
        "MAKE_DATE": exp.DateFromParts.from_arg_list,
        "MAKE_INTERVAL": _build_make_interval,
        "MAKE_TIME": exp.TimeFromParts.from_arg_list,
        "MAKE_TIMESTAMP": exp.TimestampFromParts.from_arg_list,
        "NOW": exp.CurrentTimestamp.from_arg_list,
        "REGEXP_REPLACE": _build_regexp_replace,
        "STDDEV": lambda args: exp.Stddev(this=seq_get(args, 0), null_on_insufficient_samples=True),
        "STDDEV_SAMP": lambda args: exp.StddevSamp(
            this=seq_get(args, 0), null_on_insufficient_samples=True
        ),
        "TO_CHAR": build_formatted_time(exp.TimeToStr),
        "TO_DATE": build_formatted_time(exp.StrToDate),
        "TO_TIMESTAMP": _build_to_timestamp,
        "UNNEST": exp.Explode.from_arg_list,
        "SHA256": lambda args: exp.SHA2Digest(
            this=seq_get(args, 0), length=exp.Literal.number(256)
        ),
        "SHA384": lambda args: exp.SHA2Digest(
            this=seq_get(args, 0), length=exp.Literal.number(384)
        ),
        "SHA512": lambda args: exp.SHA2Digest(
            this=seq_get(args, 0), length=exp.Literal.number(512)
        ),
        "LEVENSHTEIN_LESS_EQUAL": _build_levenshtein_less_equal,
        "JSON_OBJECT_AGG": lambda args: exp.JSONObjectAgg(expressions=args),
        "JSONB_OBJECT_AGG": exp.JSONBObjectAgg.from_arg_list,
        "VARIANCE": lambda args: exp.Variance(
            this=seq_get(args, 0), null_on_insufficient_samples=True
        ),
        "VAR_SAMP": lambda args: exp.Variance(
            this=seq_get(args, 0), null_on_insufficient_samples=True
        ),
        "WIDTH_BUCKET": lambda args: (
            exp.WidthBucket(this=seq_get(args, 0), threshold=seq_get(args, 1))
            if len(args) == 2
            else exp.WidthBucket.from_arg_list(args)
        ),
        "UUID": lambda args: exp.cast(args[0], exp.DType.UUID) if args else exp.Uuid(),
    }

    NO_PAREN_FUNCTION_PARSERS = {
        **parser.Parser.NO_PAREN_FUNCTION_PARSERS,
        "VARIADIC": lambda self: self.expression(exp.Variadic(this=self._parse_bitwise())),
    }

    NO_PAREN_FUNCTIONS = {
        **parser.Parser.NO_PAREN_FUNCTIONS,
        TokenType.LOCALTIME: exp.Localtime,
        TokenType.LOCALTIMESTAMP: exp.Localtimestamp,
        TokenType.CURRENT_CATALOG: exp.CurrentCatalog,
        TokenType.SESSION_USER: exp.SessionUser,
        TokenType.CURRENT_SCHEMA: exp.CurrentSchema,
    }

    FUNCTION_PARSERS = {
        **parser.Parser.FUNCTION_PARSERS,
        "DATE_PART": lambda self: self._parse_date_part(self._parse_assignment()),
        "JSON_AGG": lambda self: self.expression(
            exp.JSONArrayAgg(this=self._parse_lambda(), order=self._parse_order())
        ),
        "JSONB_EXISTS": lambda self: self._parse_jsonb_exists(),
        "JSON_VALUE": lambda self: self._parse_json_value(json_path=False),
        "STRING_AGG": lambda self: self._parse_string_agg().set_kwargs(
            {"null_separator_is_empty": True}
        ),
    }

    BITWISE = {
        **parser.Parser.BITWISE,
        TokenType.HASH: exp.BitwiseXor,
    }

    EXPONENT = {
        TokenType.CARET: exp.Pow,
    }

    RANGE_PARSERS = {
        **parser.Parser.RANGE_PARSERS,
        TokenType.DAMP: binary_range_parser(exp.ArrayOverlaps),
        TokenType.DAT: lambda self, this: self.expression(
            exp.MatchAgainst(this=self._parse_bitwise(), expressions=[this])
        ),
    }

    STATEMENT_PARSERS = {
        **parser.Parser.STATEMENT_PARSERS,
        TokenType.END: lambda self: self._parse_commit_or_rollback(),
    }

    UNARY_PARSERS = {
        **parser.Parser.UNARY_PARSERS,
        TokenType.PLUS: lambda self: self.expression(exp.Pos(this=self._parse_unary())),
        TokenType.AT_SIGN: lambda self: self.expression(exp.Abs(this=self._parse_term())),
        # The `~` token is remapped from TILDE to RLIKE in Postgres due to the binary REGEXP LIKE operator
        TokenType.RLIKE: lambda self: self.expression(exp.BitwiseNot(this=self._parse_unary())),
    }

    JSON_ARROWS_REQUIRE_JSON_TYPE = True

    COLUMN_OPERATORS = {
        k: v
        for k, v in parser.Parser.COLUMN_OPERATORS.items()
        if k
        not in (
            TokenType.ARROW,
            TokenType.DARROW,
            TokenType.HASH_ARROW,
            TokenType.DHASH_ARROW,
            TokenType.PLACEHOLDER,
        )
    }

    JSON_OPERATORS = {
        TokenType.ARROW: lambda self, this, path: self.validate_expression(
            build_json_extract_path(
                exp.JSONExtract, arrow_req_json_type=self.JSON_ARROWS_REQUIRE_JSON_TYPE
            )([this, path])
        ),
        TokenType.DARROW: lambda self, this, path: self.validate_expression(
            build_json_extract_path(
                exp.JSONExtractScalar, arrow_req_json_type=self.JSON_ARROWS_REQUIRE_JSON_TYPE
            )([this, path])
        ),
        TokenType.HASH_ARROW: parser.build_jsonb_extract,
        TokenType.DHASH_ARROW: parser.build_jsonb_extract_scalar,
        TokenType.PLACEHOLDER: parser.build_jsonb_contains_top_key,
    }

    ARG_MODE_TOKENS: t.ClassVar = {TokenType.IN, TokenType.OUT, TokenType.INOUT, TokenType.VARIADIC}

    def _parse_parameter_mode(self) -> TokenType | None:
        """
        Parse PostgreSQL function parameter mode (IN, OUT, INOUT, VARIADIC).

        Disambiguates between mode keywords and identifiers with the same name:
        - MODE TYPE      -> keyword is identifier (e.g., "out INT")
        - MODE NAME TYPE -> keyword is mode (e.g., "OUT x INT")

        Returns:
            Mode token type if current token is a mode keyword, None otherwise.
        """
        if not self._match_set(self.ARG_MODE_TOKENS, advance=False) or not self._next:
            return None

        mode_token = self._curr

        # Check Pattern 1: MODE TYPE
        # Try parsing next token as a built-in type (not UDT)
        # If successful, the keyword is an identifier, not a mode
        is_followed_by_builtin_type = self._try_parse(
            lambda: (
                self._advance()  # type: ignore
                or self._parse_types(check_func=False, allow_identifiers=False)
            ),
            retreat=True,
        )
        if is_followed_by_builtin_type:
            return None  # Pattern: "out INT" -> out is parameter name

        # Check Pattern 2: MODE NAME TYPE
        # If next token is an identifier, check if there's a type after it
        # The type can be built-in or user-defined (allow_identifiers=True)
        if self._next.token_type not in self.ID_VAR_TOKENS:
            return None

        is_followed_by_any_type = self._try_parse(
            lambda: (
                self._advance(2)  # type: ignore
                or self._parse_types(check_func=False, allow_identifiers=True)
            ),
            retreat=True,
        )

        if is_followed_by_any_type:
            return mode_token.token_type  # Pattern: "OUT x INT" -> OUT is mode

        return None

    def _create_mode_constraint(self, param_mode: TokenType) -> exp.InOutColumnConstraint:
        """
        Create parameter mode constraint for function parameters.

        Args:
            param_mode: The parameter mode token (IN, OUT, INOUT, or VARIADIC).

        Returns:
            InOutColumnConstraint expression representing the parameter mode.
        """
        return self.expression(
            exp.InOutColumnConstraint(
                input_=(param_mode in {TokenType.IN, TokenType.INOUT}),
                output=(param_mode in {TokenType.OUT, TokenType.INOUT}),
                variadic=(param_mode == TokenType.VARIADIC),
            )
        )

    def _parse_function_parameter(self) -> exp.Expr | None:
        param_mode = self._parse_parameter_mode()

        if param_mode:
            self._advance()

        # Parse parameter name and type
        param_name = self._parse_id_var()
        column_def = self._parse_column_def(this=param_name, computed_column=False)

        # Attach mode as constraint
        if param_mode and column_def:
            constraint = self._create_mode_constraint(param_mode)
            column_def.set("constraints", [constraint] + column_def.args.get("constraints", []))

        return column_def

    def _parse_query_parameter(self) -> exp.Expr | None:
        this = (
            self._parse_wrapped(self._parse_id_var)
            if self._match(TokenType.L_PAREN, advance=False)
            else None
        )
        self._match_text_seq("S")
        return self.expression(exp.Placeholder(this=this))

    def _parse_date_part(self, part: exp.Expr | None) -> exp.Extract:
        self._match(TokenType.COMMA)
        if part and part.is_string and exp.SAFE_IDENTIFIER_RE.fullmatch(part.name):
            part = exp.var(part.name.upper())

        extract = self._build_extract(part, self._parse_assignment())
        extract.set("date_part", True)
        return extract

    def _build_extract(self, part: exp.Expr | None, value: exp.Expr | None) -> exp.Extract:
        extract = super()._build_extract(part, value)
        if isinstance(part, (exp.Var, exp.Literal)) and part.name.upper() in ("DOW", "DOY"):
            extract.set("uses_session_timezone", True)
            if part.name.upper() == "DOW":
                extract.set("zero_based_dow", True)
        return extract

    def _parse_convert(self, strict: bool, safe: bool | None = None) -> exp.Expr | None:
        args = self._parse_csv(self._parse_assignment)
        return self.validate_expression(
            exp.ConvertToCharset(
                this=seq_get(args, 0), source=seq_get(args, 1), dest=seq_get(args, 2)
            ),
            args,
        )

    def _parse_unique(self) -> exp.UniqueColumnConstraint:
        return self.expression(
            exp.UniqueColumnConstraint(
                nulls=self._match_text_seq("NULLS", "NOT", "DISTINCT"),
                this=self._parse_schema(),
                include=self._parse_index_params(),
                options=self._parse_key_constraint_options(),
            )
        )

    def _parse_primary_key(
        self,
        wrapped_optional: bool = False,
        in_props: bool = False,
        named_primary_key: bool = False,
    ) -> exp.PrimaryKeyColumnConstraint | exp.PrimaryKey:
        this = super()._parse_primary_key(wrapped_optional, in_props, named_primary_key)
        if isinstance(this, exp.PrimaryKeyColumnConstraint):
            this.set("include", self._parse_index_params())
            this.set("options", this.args["options"] + self._parse_key_constraint_options())
        return this

    def _parse_jsonb_exists(self) -> exp.JSONBExists:
        return self.expression(
            exp.JSONBExists(
                this=self._parse_bitwise(),
                path=self._match(TokenType.COMMA)
                and self.dialect.to_json_path(self._parse_bitwise()),
            )
        )

    def _parse_generated_as_identity(
        self,
    ) -> (
        exp.GeneratedAsIdentityColumnConstraint
        | exp.ComputedColumnConstraint
        | exp.GeneratedAsRowColumnConstraint
    ):
        this = super()._parse_generated_as_identity()

        if self._match_text_seq("STORED"):
            this = self.expression(exp.ComputedColumnConstraint(this=this.expression))

        return this

    def _parse_user_defined_type(self, identifier: exp.Identifier) -> exp.Expr | None:
        udt_type: exp.Identifier | exp.Dot = identifier

        while self._match(TokenType.DOT):
            part = self._parse_id_var()
            if part:
                udt_type = exp.Dot(this=udt_type, expression=part)

        return exp.DataType.build(udt_type, udt=True)

    def _parse_statement(self) -> exp.Expr | None:
        expression = super()._parse_statement()
        if expression is None:
            return expression

        brackets = list(expression.find_all(exp.Bracket))
        pending = {
            id(bracket)
            for bracket in brackets
            if "index_input_type" not in bracket.args
            and len(bracket.expressions) == 1
            and not isinstance(bracket.expressions[0], exp.Slice)
            and not bracket.args.get("json_access")
        }
        if not pending:
            return expression

        from sqlglot.optimizer.qualify import qualify

        analysis = expression.copy()
        pairs = list(zip(brackets, analysis.find_all(exp.Bracket)))
        try:
            qualify(
                analysis,
                dialect=self.dialect,
                expand_alias_refs=False,
                expand_stars=False,
                quote_identifiers=False,
            )
        except OptimizeError:
            return expression

        for node in analysis.walk():
            # Cast.type falls back to its declared target when _type is None.
            node.type = exp.DType.UNKNOWN if node.is_cast else None
            if node.is_number or (isinstance(node, exp.Neg) and node.this.is_number):
                node.type = _array_element_type([node])
            elif isinstance(node, exp.Cast) and node.to.is_type(*exp.DataType.NUMERIC_TYPES):
                # Only the source numeric category is needed for index coercion.
                node.type = exp.DataType.build(node.to.this)
            elif isinstance(node, exp.Array) and (dtype := node.args.get("element_type")):
                node.type = exp.DataType(
                    this=exp.DType.ARRAY, expressions=[dtype.copy()], nested=True
                )

        # Reuse scope/VALUES inference without assuming generic function return
        # types or treating PostgreSQL decimal tokens as DOUBLE.
        metadata = {
            kind: spec
            for kind, spec in self.dialect.EXPRESSION_METADATA.items()
            if kind
            in (
                exp.Alias,
                exp.Paren,
                exp.Abs,
                exp.Add,
                exp.Sub,
                exp.Mul,
                exp.Mod,
                exp.Neg,
                exp.Cast,
                exp.TryCast,
                exp.Null,
                exp.Bracket,
            )
        }
        metadata[exp.Cast] = {
            "annotator": lambda annotator, node: annotator._set_type(
                node,
                node.to
                if not node.to.is_type(exp.DType.ARRAY)
                or (node.this.type and node.this.type.is_type(exp.DType.ARRAY))
                else exp.DType.UNKNOWN,
            )
        }
        annotate_types(
            analysis, dialect=self.dialect, expression_metadata=metadata, overwrite_types=False
        )
        for bracket, inferred in pairs:
            array_type = inferred.this.type
            if id(bracket) in pending and (
                bracket.args.get("negative_index") is False
                or (array_type and array_type.is_type(exp.DType.ARRAY))
            ):
                index = bracket.expressions[0]
                if index.type and not index.is_type(*exp.DataType.INTEGER_TYPES):
                    bracket.set("offset", self.dialect.INDEX_OFFSET)
                bracket.set("negative_index", False)
                if array_type and array_type.is_type(exp.DType.ARRAY):
                    bracket.this.type = array_type.copy()
                dtype = inferred.expressions[0].type
                if dtype and dtype.is_type(*exp.DataType.NUMERIC_TYPES):
                    bracket.set("index_input_type", dtype.copy())
        return expression

    def _parse_bracket(self, this: exp.Expr | None = None) -> exp.Expr | None:
        expression = super()._parse_bracket(this)
        if isinstance(expression, exp.Array) and "element_type" not in expression.args:
            dtype = _array_element_type(expression.expressions)
            if dtype:
                expression.set("element_type", dtype)
        bracket = expression
        while isinstance(bracket, exp.Bracket):
            if bracket.this.is_type(exp.DType.ARRAY) and not any(
                isinstance(index, exp.Slice) for index in bracket.expressions
            ):
                bracket.set("negative_index", False)
                if len(bracket.expressions) == 1:
                    index = bracket.expressions[0].unnest()
                    if isinstance(index, exp.Cast):
                        dtype = index.to
                    elif isinstance(index, exp.Null):
                        dtype = exp.DataType.build(exp.DType.UNKNOWN)
                    elif isinstance(index, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod)):
                        dtype = _array_element_type([index.left, index.right])
                    else:
                        dtype = _array_element_type([index])
                    if dtype:
                        bracket.set("index_input_type", dtype.copy())
                    elif index.type and not index.is_type(*exp.DataType.INTEGER_TYPES):
                        # The base parser only normalizes already-integer indexes.
                        bracket.set("offset", self.dialect.INDEX_OFFSET)
            bracket = bracket.this
        return expression

    def build_cast(self, strict: bool, **kwargs) -> exp.Expr:
        result = super().build_cast(strict, **kwargs)
        if (
            type(result) is exp.Cast
            and result.this.is_string
            and result.to.is_type(exp.DType.ARRAY)
            and len(result.to.expressions) == 1
            and result.to.expressions[0].is_type(exp.DType.TEXT)
        ):
            array = parse_postgres_array_literal(result.this.name)
            if array is not None:
                if array.expressions:
                    array.set("element_type", result.to.expressions[0].copy())
                result.set("this", array)
        return result

    def _parse_window(self, this: exp.Expr | None, alias: bool = False) -> exp.Expr | None:
        result = super()._parse_window(this, alias=alias)
        if isinstance(this, exp.PERCENTILES) and isinstance(this.parent, exp.WithinGroup):
            probabilities = this.this.unnest()
            if (
                isinstance(probabilities, exp.Array)
                and not probabilities.find(exp.Query, exp.Column, exp.Placeholder)
                and not any(
                    cast.to.is_type(exp.DType.ARRAY) for cast in probabilities.find_all(exp.Cast)
                )
            ):

                def resolve(array: exp.Array) -> exp.DataType:
                    element = exp.DataType.build(exp.DType.DOUBLE)
                    for value in array.expressions:
                        child = value.unnest()
                        if isinstance(child, exp.Array):
                            element = resolve(child)
                    # Both PG percentile signatures coerce probability arrays
                    # to float8[], regardless of a NUMERIC constructor's scale.
                    array.set("element_type", element)
                    return exp.DataType(
                        this=exp.DType.ARRAY, expressions=[element.copy()], nested=True
                    )

                resolve(probabilities)
        return result
