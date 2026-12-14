"""
Side-effect tables and classifier shared by the JVM-language analyzers
(Java, Kotlin). Pure functions of plain values; no parser state.
"""

from __future__ import annotations

from legacy2mcp.analysis.analyzers.common import sql_effect
from legacy2mcp.analysis.model import SideEffect

DB_TYPES = {
    "JdbcTemplate", "NamedParameterJdbcTemplate", "EntityManager",
    "Connection", "Statement", "PreparedStatement", "CallableStatement",
    "DataSource", "MongoTemplate", "Session",
}
DB_READ_METHODS = {
    "query", "queryForObject", "queryForList", "queryForRowSet", "queryForMap",
    "find", "findById", "findAll", "findOne", "findAllById", "count", "existsById",
    "createQuery", "createNativeQuery", "getById", "getBy", "getOne", "executeQuery",
}
DB_WRITE_METHODS = {
    "update", "batchUpdate", "execute", "save", "saveAll", "saveAndFlush",
    "delete", "deleteById", "deleteAll", "deleteAllById", "remove", "persist",
    "merge", "flush", "executeUpdate",
}

HTTP_CLIENT_TYPES = {
    "RestTemplate", "AsyncRestTemplate", "RestClient", "WebClient",
    "HttpClient", "HttpURLConnection", "HttpsURLConnection",
    "OkHttpClient", "CloseableHttpClient",
}

EMAIL_TYPES = {
    "JavaMailSender", "JavaMailSenderImpl", "MailSender",
    "MimeMessageHelper", "SimpleMailMessage", "SendGrid",
    "SesClient", "AmazonSimpleEmailService",
}

QUEUE_TYPES = {
    "KafkaTemplate", "JmsTemplate", "RabbitTemplate",
    "AmqpTemplate", "SqsTemplate", "MessageProducer",
}

PAYMENT_FQN_PREFIXES = (
    "com.stripe.", "com.paypal.", "com.braintreegateway.",
    "com.squareup.", "com.razorpay.", "com.adyen.",
)
PAYMENT_STATIC_CLASSES = {"Stripe", "PayPal", "BraintreeGateway"}

AUTH_TYPES = {
    "PasswordEncoder", "BCryptPasswordEncoder",
    "Argon2PasswordEncoder", "PBKDF2PasswordEncoder",
}

FILE_TYPES = {
    "Files", "FileOutputStream", "FileWriter", "BufferedWriter", "PrintWriter",
}


def classify(
    *,
    method_name: str,
    obj_text: str,
    receiver_type: str,
    receiver_fqn: str,
    display_call: str,
    line: int,
    first_arg: str | None,
    wildcard_imports: list[str],
) -> SideEffect | None:
    """Classify a JVM receiver/method call into a side effect, if any."""

    # 1. SQL / Database queries
    if first_arg:
        parsed_sql = sql_effect(first_arg)
        if parsed_sql is not None:
            op, detail, verb = parsed_sql
            return SideEffect(
                kind="db",
                op=op,
                call=display_call,
                line=line,
                detail=detail,
                verb=verb,
            )

    is_http_session = receiver_type in ("HttpSession", "Session") and "servlet" in receiver_fqn
    is_db_type = (
        not is_http_session
        and (
            receiver_type in DB_TYPES
            or receiver_type.endswith(("Repository", "Repo", "Dao", "Mapper"))
        )
    )
    if is_db_type:
        if method_name in DB_READ_METHODS or method_name.startswith(("find", "get", "count")):
            return SideEffect(
                kind="db",
                op="read",
                call=display_call,
                line=line,
                detail=receiver_type or obj_text,
                verb=method_name,
            )
        if method_name in DB_WRITE_METHODS or method_name.startswith(("save", "update", "delete", "remove", "insert")):
            return SideEffect(
                kind="db",
                op="write",
                call=display_call,
                line=line,
                detail=receiver_type or obj_text,
                verb=method_name,
            )

    # 2. Outbound HTTP calls (strictly by HTTP client type)
    if receiver_type in HTTP_CLIENT_TYPES:
        if method_name in ("getForObject", "getForEntity", "get"):
            return SideEffect(
                kind="http_out",
                op="read",
                call=display_call,
                line=line,
                detail=first_arg or "",
                verb="GET",
            )
        if method_name in ("postForObject", "postForEntity", "post", "put", "delete", "patchForObject"):
            verb = method_name.replace("ForObject", "").replace("ForEntity", "").upper()
            return SideEffect(
                kind="http_out",
                op="write",
                call=display_call,
                line=line,
                detail=first_arg or "",
                verb=verb,
            )
        if method_name in ("exchange", "send"):
            return SideEffect(
                kind="http_out",
                op="unknown",
                call=display_call,
                line=line,
                detail=first_arg or "",
                verb=method_name,
            )

    # 3. Email (by mail sender type or Transport.send)
    if receiver_type in EMAIL_TYPES or (obj_text == "Transport" and method_name == "send"):
        if method_name in ("send", "sendMail", "sendEmail"):
            return SideEffect(
                kind="email",
                op="write",
                call=display_call,
                line=line,
                verb="send",
            )

    # 4. Payment (strictly by payment SDK FQN / wildcard / static class)
    is_payment_sdk = (
        receiver_fqn.startswith(PAYMENT_FQN_PREFIXES)
        or obj_text in PAYMENT_STATIC_CLASSES
        or (
            obj_text in ("Charge", "PaymentIntent", "Refund", "Payment")
            and any(w.startswith(p.rstrip(".")) for w in wildcard_imports for p in PAYMENT_FQN_PREFIXES)
        )
    )
    if is_payment_sdk:
        if method_name in ("create", "refund", "capture", "authorize", "execute"):
            return SideEffect(
                kind="payment",
                op="write",
                call=display_call,
                line=line,
                detail=receiver_type or obj_text,
                verb=method_name,
            )
        if method_name in ("retrieve", "get", "list", "search"):
            return SideEffect(
                kind="payment",
                op="read",
                call=display_call,
                line=line,
                detail=receiver_type or obj_text,
                verb=method_name,
            )

    # 5. Message Queues (JMS, Kafka, RabbitMQ)
    if receiver_type in QUEUE_TYPES:
        if method_name in ("send", "convertAndSend", "publish"):
            return SideEffect(
                kind="queue",
                op="write",
                call=display_call,
                line=line,
                detail=first_arg or receiver_type or obj_text,
                verb=method_name,
            )

    # 6. File writes
    if obj_text == "Files" or receiver_type in FILE_TYPES:
        if method_name in ("write", "delete", "deleteIfExists", "copy", "move", "createFile", "createDirectory"):
            return SideEffect(
                kind="file",
                op="write",
                call=display_call,
                line=line,
                verb=method_name,
            )

    # 7. Auth writes/reads
    if receiver_type in AUTH_TYPES or obj_text == "SecurityContextHolder":
        if method_name in ("encode", "hash", "setAuthentication"):
            return SideEffect(kind="auth", op="write", call=display_call, line=line, verb=method_name)
        if method_name in ("matches", "verify"):
            return SideEffect(kind="auth", op="read", call=display_call, line=line, verb=method_name)

    return None
