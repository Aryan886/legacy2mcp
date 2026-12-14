from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest

from legacy2mcp.analysis.analyzers import kotlin
from legacy2mcp.analysis.analyzers.kotlin import (
    _FUN_DECL_RE,
    entry_marker_lines,
    lost_entry_lines,
    module_name,
    strip_comments,
    strip_noncode,
)
from legacy2mcp.analysis.walk import MAX_FILE_BYTES, SourceFile

pytestmark = pytest.mark.skipif(not kotlin.available(), reason="tree-sitter-kotlin not installed")


def _analyze(rel: str, code: str):
    # The plan's snippets open with `'''\n` but their line assertions count the
    # first content line as line 1, so drop the leading blank lines after dedent.
    analyzer = kotlin.KotlinAnalyzer()
    text = textwrap.dedent(code).lstrip("\n")
    return analyzer.analyze(SourceFile(path=Path(rel), rel=rel, language="kotlin"), text)


def _func(result, qualname):
    return next(f for f in result.module.functions if f.qualname == qualname)


def _effects(result, qualname):
    return [(e.kind, e.op, e.detail) for e in _func(result, qualname).side_effects]


def test_package_imports_and_module_name():
    result = _analyze("src/main/kotlin/com/shop/OrderController.kt", '''
        package com.shop.controller
        import com.shop.service.OrderService
        import com.shop.repository.OrderRepository as Orders
        import org.springframework.web.bind.annotation.*
        class OrderController(private val orders: OrderService)
    ''')
    m = result.module
    assert m.language == "kotlin" and m.parse_error is None
    assert m.name == "com.shop.controller.OrderController"
    assert m.imports == {"OrderService": "com.shop.service.OrderService", "Orders": "com.shop.repository.OrderRepository"}
    assert [c.name for c in m.classes] == ["OrderController"] and m.classes[0].methods == []


def test_methods_qualnames_params_and_suspend():
    result = _analyze("OrderService.kt", '''
        package com.shop
        class OrderService(private val repo: OrderRepository) {
            suspend fun find(id: Long): Order? = repo.findById(id)
            fun create(req: CreateOrder): Order = repo.save(req)
        }
    ''')
    assert [f.qualname for f in result.module.functions] == ["OrderService.find", "OrderService.create"]
    find = _func(result, "OrderService.find")
    assert find.is_async is True and find.line == 3
    assert [(p.name, p.type) for p in find.params] == [("id", "Long")]


def test_nested_types_companion_and_top_level_functions():
    result = _analyze("Registry.kt", '''
        package com.shop
        object PaymentClient {
            fun charge(amount: Int) {}
        }
        class Outer {
            class Inner {
                fun ping() {}
            }
            companion object {
                fun make(): Outer = Outer()
            }
        }
        fun Application.module() {
            PaymentClient.charge(1)
        }
    ''')
    assert result.module.name == "com.shop.PaymentClient"
    assert {c.name: c.methods for c in result.module.classes} == {
        "PaymentClient": ["PaymentClient.charge"], "Outer": [], "Outer.Inner": ["Outer.Inner.ping"],
        "Outer.Companion": ["Outer.Companion.make"]}
    assert "module" in [f.qualname for f in result.module.functions]


def test_overloads_merge_into_one_function():
    result = _analyze("Calc.kt", '''
        package com.shop
        class Calc {
            fun add(a: Int): Int = a
            fun add(a: Int, b: Int): Int = a + b
        }
    ''')
    f = _func(result, "Calc.add")
    assert f.line == 3 and f.end_line == 4 and [p.name for p in f.params] == ["a"]
    assert [f.qualname for f in result.module.functions].count("Calc.add") == 1


def test_module_name_fallbacks():
    assert module_name("com.shop", None, "src/Routes.kt") == "com.shop.RoutesKt"
    assert module_name("", "ShopMain", "Main.kt") == "ShopMain"
    assert module_name("", None, "Util.kt") == "UtilKt"


def test_empty_and_comment_only_files():
    for code in ("", "\n\n", "/** just a comment */\n", "// note\n"):
        m = _analyze("Empty.kt", code).module
        assert m.functions == [] and m.classes == [] and m.parse_error is None


def test_crlf_line_numbers_match_lf():
    code = "package com.shop\nclass A {\n    fun one() = 1\n}\n"
    lf = _analyze("A.kt", code).module.functions
    crlf = _analyze("A.kt", code.replace("\n", "\r\n")).module.functions
    assert [(f.qualname, f.line, f.end_line) for f in crlf] == [(f.qualname, f.line, f.end_line) for f in lf]


def test_typed_receiver_call_string_and_line():
    result = _analyze("OrderController.kt", '''
        package com.shop.controller
        import com.shop.service.OrderService
        class OrderController(private val orders: OrderService) {
            fun create(req: CreateOrder): Order {
                return orders.create(req)
            }
        }
    ''')
    f = _func(result, "OrderController.create")
    assert f.calls == ["com.shop.service.OrderService.OrderService.create"]
    assert f.call_sites == {"com.shop.service.OrderService.OrderService.create": 5}


# Receiver resolution: a receiver split over lines or interrupted by a
# comment keeps its identifier path; `this.X` names the class member; an
# aliased or fully-qualified type spelling maps to the imported/qualified
# type; a bare call in a top-level function displays without a leading dot.

def test_receiver_split_across_lines_resolves():
    result = _analyze("Split.kt", '''
        package com.shop
        class Ctl(private val orders: OrderRepository) {
            fun oneLine(o: Order) = orders.save(o)
            fun splitLine(o: Order) {
                orders
                    .save(o)
            }
        }
    ''')
    expected = ["com.shop.OrderRepository.OrderRepository.save"]
    assert _func(result, "Ctl.oneLine").calls == expected
    assert _func(result, "Ctl.splitLine").calls == expected
    assert _effects(result, "Ctl.oneLine") == [("db", "write", "OrderRepository")]
    assert _effects(result, "Ctl.splitLine") == _effects(result, "Ctl.oneLine")
    assert all("\n" not in c for f in result.module.functions for c in f.calls)


def test_multiline_webclient_chain_writes_http_out():
    result = _analyze("Chain.kt", '''
        package com.shop
        class Ctl(private val webClient: WebClient) {
            fun chain(url: String) {
                webClient
                    .post()
                    .uri(url)
                    .retrieve()
            }
            fun chainOneLine(url: String) = webClient.post().uri(url).retrieve()
        }
    ''')
    assert _effects(result, "Ctl.chain") == [("http_out", "write", "")]
    assert _effects(result, "Ctl.chain") == _effects(result, "Ctl.chainOneLine")
    assert all("\n" not in c for f in result.module.functions for c in f.calls)


def test_space_and_comment_before_dot_keep_the_receiver():
    result = _analyze("Gap.kt", '''
        package com.shop
        class Ctl(private val orders: OrderRepository) {
            fun spaceBeforeDot(o: Order) = orders .deleteAll()
            fun commentBeforeDot(o: Order) = orders /* c */ .delete(o)
        }
    ''')
    assert _effects(result, "Ctl.spaceBeforeDot") == [("db", "write", "OrderRepository")]
    assert _effects(result, "Ctl.commentBeforeDot") == [("db", "write", "OrderRepository")]
    assert all("/*" not in c and "\n" not in c for f in result.module.functions for c in f.calls)


def test_this_property_receiver_resolves_like_the_bare_form():
    result = _analyze("ThisProp.kt", '''
        package com.shop
        import org.springframework.web.client.RestTemplate
        class OrderService(private val orders: OrderRepository, val rt: RestTemplate) {
            fun bare(id: Long) { orders.deleteById(id) }
            fun explicit(id: Long) { this.orders.deleteById(id) }
            fun http(u: String) { this.rt.getForObject(u, String::class.java) }
        }
    ''')
    assert _func(result, "OrderService.explicit").calls == _func(result, "OrderService.bare").calls
    assert _func(result, "OrderService.explicit").calls == ["com.shop.OrderRepository.OrderRepository.deleteById"]
    assert _effects(result, "OrderService.explicit") == _effects(result, "OrderService.bare")
    assert _effects(result, "OrderService.explicit") == [("db", "write", "OrderRepository")]
    assert _effects(result, "OrderService.http") == [("http_out", "read", "")]


def test_local_cannot_shadow_this_property():
    result = _analyze("Shadow.kt", '''
        package com.shop
        class Ctl(private val orders: OrderRepository) {
            fun run() {
                val orders: String = "orders"
                this.orders.deleteAll()
            }
        }
    ''')
    assert _func(result, "Ctl.run").calls == ["com.shop.OrderRepository.OrderRepository.deleteAll"]
    assert _effects(result, "Ctl.run") == [("db", "write", "OrderRepository")]


def test_aliased_import_type_maps_to_the_imported_type():
    result = _analyze("Alias.kt", '''
        package com.shop
        import com.shop.repository.OrderRepository as Orders
        class Ctl(private val repo: Orders) {
            fun purge() = repo.deleteAll()
        }
    ''')
    assert _func(result, "Ctl.purge").calls == [
        "com.shop.repository.OrderRepository.OrderRepository.deleteAll"
    ]
    assert _effects(result, "Ctl.purge") == [("db", "write", "OrderRepository")]


def test_fully_qualified_type_reference_classifies_by_its_simple_name():
    result = _analyze("Fqn.kt", '''
        package com.shop
        class Ctl(
            private val mail: org.springframework.mail.javamail.JavaMailSender,
            private val jdbc: org.springframework.jdbc.core.JdbcTemplate,
        ) {
            fun notify() { mail.send(null) }
            fun migrate() { jdbc.update("DELETE FROM orders") }
        }
    ''')
    assert _func(result, "Ctl.notify").calls == ["org.springframework.mail.javamail.JavaMailSender.send"]
    assert _effects(result, "Ctl.notify") == [("email", "write", "")]
    assert _func(result, "Ctl.migrate").calls == ["org.springframework.jdbc.core.JdbcTemplate.update"]
    assert _effects(result, "Ctl.migrate") == [("db", "write", "orders")]


def test_dotted_local_type_is_fully_qualified():
    result = _analyze("FqnLocal.kt", '''
        package com.shop
        import org.springframework.web.client.RestTemplate
        class Ctl(private val rt: RestTemplate) {
            fun fetch(u: String) {
                val x: org.springframework.web.client.RestTemplate = rt
                x.getForObject(u, String::class.java)
            }
        }
    ''')
    assert _func(result, "Ctl.fetch").calls == ["org.springframework.web.client.RestTemplate.getForObject"]
    assert _effects(result, "Ctl.fetch") == [("http_out", "read", "")]


def test_aliased_repository_resolves_cross_file():     # mirrors test_cross_file_injected_call_resolves
    from legacy2mcp.analysis.graph.resolve import Resolver

    caller = _analyze("Controller.kt", "package com.shop.web\n"
                      "import com.shop.data.OrderRepository as Orders\n"
                      "class OrderController(private val repo: Orders) {\n"
                      "    fun purge() = repo.deleteAll()\n}\n")
    repo = _analyze("Repository.kt", "package com.shop.data\n"
                    "class OrderRepository {\n    fun deleteAll() {}\n}\n")
    resolver = Resolver([caller.module, repo.module])
    target = resolver.function(_func(caller, "OrderController.purge").calls[0],
                               caller_module=caller.module, caller_qualname="OrderController.purge")
    assert target == "Repository.kt::OrderRepository.deleteAll"


def test_top_level_property_keeps_type_arguments_out_of_its_type():
    result = _analyze("Top.kt", '''
        package com.shop
        val orders: JpaRepository<Order, Long> = TODO()
        fun a(x: Order) { orders.save(x) }
    ''')
    assert _func(result, "a").calls == ["com.shop.JpaRepository.JpaRepository.save"]
    assert _effects(result, "a") == [("db", "write", "JpaRepository")]


def test_bare_call_in_top_level_extension_displays_without_leading_dot():
    result = _analyze("Ext.kt", '''
        package com.shop
        fun OrderRepository.purge() = deleteAll()
    ''')
    assert _func(result, "purge").side_effects[0].call == "deleteAll"


def test_same_package_type_without_import():
    result = _analyze("OrderService.kt", '''
        package com.shop.service
        class OrderService(private val repo: OrderRepository) {
            fun all() = repo.findAll()
        }
    ''')
    assert _func(result, "OrderService.all").calls == ["com.shop.service.OrderRepository.OrderRepository.findAll"]


def test_nested_object_companion_and_bare_calls():
    result = _analyze("Calls.kt", '''
        package com.shop
        import com.shop.other.Outer
        class Caller(private val inner: Outer.Inner, val orders: OrderService) {
            fun run() {
                inner.ping()
                Registry.reset()
                OrderService.Companion.new()
                validate()
                helper()
            }
            fun validate() {}
        }
        object Registry {
            fun reset() {}
        }
        fun helper() {}
    ''')
    assert _func(result, "Caller.run").calls == [
        "com.shop.Caller.Caller.validate",
        "com.shop.OrderService.OrderService.Companion.new",
        "com.shop.Registry.Registry.reset",
        "com.shop.other.Outer.Outer.Inner.ping",
        "helper",
    ]


def test_inferred_initializers_and_extension_receiver():
    result = _analyze("Routes.kt", '''
        package com.shop
        import com.shop.service.OrderService
        class Holder {
            private val svc = OrderService()
            lateinit var late: OrderService
            fun a() = svc.create()
            fun b() = late.create()
        }
        fun Route.orderRoutes(service: OrderService) {
            service.create()
        }
    ''')
    target = "com.shop.service.OrderService.OrderService.create"
    assert _func(result, "Holder.a").calls == [target]
    assert _func(result, "Holder.b").calls == [target]
    assert _func(result, "orderRoutes").calls == [target]


def test_cross_file_injected_call_resolves():                       # mirrors tests/test_analysis_java.py:389-415
    from legacy2mcp.analysis.graph.resolve import Resolver

    controller = _analyze("Controller.kt", "package com.shop\nimport com.shop.svc.OrderService\n"
                          "class OrderController(private val orders: OrderService) {\n    fun create() = orders.create()\n}\n")
    service = _analyze("Service.kt", "package com.shop.svc\nclass OrderService {\n    fun create() = 1\n}\n")
    resolver = Resolver([controller.module, service.module])
    target = resolver.function(_func(controller, "OrderController.create").calls[0],
                               caller_module=controller.module, caller_qualname="OrderController.create")
    assert target == "Service.kt::OrderService.create"


def test_constructor_calls_are_not_recorded():
    result = _analyze("Factory.kt", '''
        package com.shop
        import com.shop.other.Outer
        import java.util.HashMap
        class ThingFactory {
            fun make(): Outer = Outer()
            fun map(): HashMap = HashMap()
            fun reset(): Unit = Registry.reset()
            fun registry(): Registry = Registry()
        }
        object Registry {
            fun reset() {}
        }
    ''')
    assert _func(result, "ThingFactory.make").calls == []
    assert _func(result, "ThingFactory.map").calls == []
    assert _func(result, "ThingFactory.registry").calls == []
    assert _func(result, "ThingFactory.reset").calls == ["com.shop.Registry.Registry.reset"]


def test_spring_data_repository_effects():
    result = _analyze("OrderService.kt", '''
        package com.shop
        class OrderService(private val orders: OrderRepository) {
            fun all() = orders.findAll()
            fun save(o: Order) = orders.save(o)
        }
    ''')
    assert _effects(result, "OrderService.all") == [("db", "read", "OrderRepository")]
    assert _effects(result, "OrderService.save") == [("db", "write", "OrderRepository")]


def test_spring_data_interface_declared_in_file_with_nonstandard_name():
    result = _analyze("OwnerStore.kt", '''
        package com.shop
        import org.springframework.data.repository.CrudRepository
        interface OwnerStore : CrudRepository<Owner, Long> {
            fun findByName(name: String): Owner?
        }
        class OwnerService(private val store: OwnerStore) {
            fun get(name: String) = store.findByName(name)
            fun put(o: Owner) = store.save(o)
        }
    ''')
    assert _effects(result, "OwnerService.get") == [("db", "read", "OwnerStore")]
    assert _effects(result, "OwnerService.put") == [("db", "write", "OwnerStore")]


def test_jdbc_template_and_literal_sql():
    result = _analyze("AuditService.kt", '''
        package com.shop
        import org.springframework.jdbc.core.JdbcTemplate
        class AuditService(private val jdbc: JdbcTemplate) {
            fun count() = jdbc.queryForObject("select count(*) from audit_log", Long::class.java)
            fun clear() = jdbc.update("delete from audit_log")
        }
    ''')
    assert _effects(result, "AuditService.count") == [("db", "read", "audit_log")]
    assert _effects(result, "AuditService.clear") == [("db", "write", "audit_log")]


def test_exposed_write_and_read_with_evidence():
    result = _analyze("OrderTable.kt", '''
        package com.shop.table
        import org.jetbrains.exposed.dao.id.IntIdTable
        import org.jetbrains.exposed.sql.deleteWhere
        object OrderTable : IntIdTable("orders") {
            val status = varchar("status", 32)
        }
        class Orders {
            fun add() = OrderTable.insert { it[status] = "new" }
            fun all() = OrderTable.selectAll()
            fun purge() = OrderTable.deleteWhere { OrderTable.status eq "old" }
        }
    ''')
    assert _effects(result, "Orders.add") == [("db", "write", "OrderTable")]
    assert _effects(result, "Orders.all") == [("db", "read", "OrderTable")]
    assert _effects(result, "Orders.purge") == [("db", "write", "OrderTable")]


def test_exposed_rule_needs_evidence_and_a_type_receiver():
    result = _analyze("NoEvidence.kt", '''
        package com.shop
        class OrderService(private val svc: Helper) {
            fun a() = svc.update(1)
            fun b() = Orders.update {}
        }
    ''')
    assert _effects(result, "OrderService.a") == []
    assert _effects(result, "OrderService.b") == []


def test_http_mail_payment_queue_effects():
    result = _analyze("PaymentService.kt", '''
        package com.shop.service
        import com.stripe.model.Charge
        import org.springframework.mail.javamail.JavaMailSender
        import org.springframework.kafka.core.KafkaTemplate
        import org.springframework.web.client.RestTemplate
        class PaymentService(private val http: RestTemplate, private val mail: JavaMailSender, private val kafka: KafkaTemplate<String, Order>) {
            fun charge(req: PaymentRequest): Receipt {
                val r = http.postForObject("https://payments.example.com/charge", req, Receipt::class.java)
                Charge.create(mapOf("amount" to 1))
                mail.send(r)
                kafka.send("orders", r)
                return r
            }
            fun peek() = http.getForObject("/internal/health", String::class.java)
        }
    ''')
    assert _effects(result, "PaymentService.charge") == [
        ("http_out", "write", "https://payments.example.com/charge"),
        ("payment", "write", "Charge"),
        ("email", "write", ""),
        ("queue", "write", "orders"),
    ]
    assert _effects(result, "PaymentService.peek") == [("http_out", "read", "/internal/health")]


def test_fully_qualified_stripe_local_is_a_payment():
    # Round-1 item 7c: a local typed with the fully-qualified Stripe class
    # resolves the same payment effect as the imported spelling.
    result = _analyze("Pay.kt", '''
        package com.shop
        class Pay {
            fun go() {
                val c: com.stripe.model.Charge = TODO()
                c.create(mapOf("amount" to 1))
            }
        }
    ''')
    assert _effects(result, "Pay.go") == [("payment", "write", "Charge")]


def test_ordinary_service_and_logger_have_no_effects():
    result = _analyze("OrderController.kt", '''
        package com.shop
        class OrderController(private val orders: OrderService, private val log: Logger) {
            fun create(req: CreateOrder) {
                log.info("creating")
                orders.create(req)
            }
        }
    ''')
    assert _effects(result, "OrderController.create") == []


def test_spring_routes_params_and_security():
    result = _analyze("OrderController.kt", '''
        package com.shop.controller
        import org.springframework.security.access.prepost.PreAuthorize
        import org.springframework.web.bind.annotation.*
        @RestController
        @RequestMapping("/api/orders")
        class OrderController(private val orders: OrderService) {
            @GetMapping
            fun list(@RequestParam(name = "status", required = false) status: String?): List<Order> = orders.findAll()
            @GetMapping("/{id}")
            fun get(@PathVariable id: Long): Order = orders.find(id)
            @PostMapping("/{id}/pay")
            @PreAuthorize("hasRole('ADMIN')")
            fun pay(@PathVariable id: Long, @RequestBody req: PaymentRequest): Receipt = orders.pay(id, req)
            @Secured("ROLE_ADMIN")
            @DeleteMapping("/{id}")
            fun remove(@PathVariable id: Long) = orders.deleteById(id)
        }
    ''')
    eps = {e.name: e for e in result.entry_points}
    assert sorted(eps) == ["DELETE /api/orders/{id}", "GET /api/orders", "GET /api/orders/{id}", "POST /api/orders/{id}/pay"]
    assert eps["GET /api/orders/{id}"].handler == "OrderController.kt::OrderController.get"
    assert eps["GET /api/orders/{id}"].framework == "spring" and eps["GET /api/orders/{id}"].method == "GET"
    assert [(p.name, p.location, p.required) for p in eps["GET /api/orders"].params] == [("status", "query", False)]
    assert [(p.name, p.location) for p in eps["POST /api/orders/{id}/pay"].params] == [("id", "path"), ("req", "body")]
    assert eps["POST /api/orders/{id}/pay"].middleware == ["spring_security.PreAuthorize"]
    assert eps["DELETE /api/orders/{id}"].middleware == ["spring_security.Secured"]
    assert "spring" in result.frameworks


def test_request_mapping_methods_and_any():
    result = _analyze("SearchController.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class SearchController {
            @RequestMapping("/search", method = [RequestMethod.POST])
            fun search() = 1
            @RequestMapping("/any")
            fun any() = 1
        }
    ''')
    eps = {e.name: e for e in result.entry_points}
    assert eps["POST /search"].method == "POST" and eps["ANY /any"].method == "ANY"


def test_class_level_security_propagates():
    result = _analyze("AdminController.kt", '''
        package com.shop
        import org.springframework.security.access.prepost.PreAuthorize
        import org.springframework.web.bind.annotation.*
        @RestController
        @PreAuthorize("hasRole('ADMIN')")
        class AdminController {
            @GetMapping("/admin/users")
            fun users() = 1
        }
    ''')
    assert result.entry_points[0].middleware == ["spring_security.PreAuthorize"]


def test_fully_qualified_annotations_and_use_site_targets():
    result = _analyze("FqController.kt", '''
        package com.shop
        class FqController {
            @field:Autowired lateinit var users: UserRepo
            @org.springframework.web.bind.annotation.GetMapping("/fq")
            fun fq() = users.findAll()
        }
    ''')
    assert [e.name for e in result.entry_points] == ["GET /fq"]
    assert _func(result, "FqController.fq").calls == ["com.shop.UserRepo.UserRepo.findAll"]


def test_scheduled_entry():
    result = _analyze("CleanupJob.kt", '''
        package com.shop
        import org.springframework.scheduling.annotation.Scheduled
        import org.springframework.stereotype.Component
        @Component
        class CleanupJob(private val repo: OrderRepository) {
            @Scheduled(cron = "0 0 * * * *")
            fun cleanup() { repo.deleteAll() }
        }
    ''')
    [ep] = result.entry_points
    assert (ep.kind, ep.framework, ep.name, ep.line) == ("scheduled_job", "spring", "job cleanup", 7)
    assert ep.handler == "CleanupJob.kt::CleanupJob.cleanup"
    assert ("db", "write", "OrderRepository") in _effects(result, "CleanupJob.cleanup")


def test_aliased_mapping_annotation_is_a_route():
    result = _analyze("AliasCtl.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.GetMapping as Get
        import org.springframework.web.bind.annotation.RestController
        @RestController
        class AliasCtl {
            @Get("/a")
            fun a(): String = "a"
        }
    ''')
    assert result.module.parse_error is None
    [ep] = result.entry_points
    assert (ep.kind, ep.method, ep.path, ep.handler) == ("http_route", "GET", "/a", "AliasCtl.kt::AliasCtl.a")


def test_qualified_annotation_is_not_shadowed_by_alias():
    # A qualified annotation keeps its own last segment: an alias of the same
    # short name (`import bar.Baz as GetMapping`) cannot steal it (item 18).
    result = _analyze("Q.kt", '''
        package com.shop
        import bar.Baz as GetMapping
        @RestController
        class Ctl {
            @org.springframework.web.bind.annotation.GetMapping("/x")
            fun x(): String = "x"
        }
    ''')
    [ep] = result.entry_points
    assert (ep.method, ep.path) == ("GET", "/x")


def test_aliased_scheduled_annotation_is_a_job():
    result = _analyze("AliasJob.kt", '''
        package com.shop
        import org.springframework.scheduling.annotation.Scheduled as Cron
        import org.springframework.stereotype.Component
        @Component
        class AliasJob {
            @Cron(fixedDelay = 1000)
            fun tick() {}
        }
    ''')
    [ep] = result.entry_points
    assert (ep.kind, ep.framework, ep.name) == ("scheduled_job", "spring", "job tick")


def test_aliased_preauthorize_is_middleware():
    result = _analyze("AliasAdmin.kt", '''
        package com.shop
        import org.springframework.security.access.prepost.PreAuthorize as Auth
        import org.springframework.web.bind.annotation.PostMapping
        import org.springframework.web.bind.annotation.RestController
        @RestController
        class AliasAdmin {
            @PostMapping("/b")
            @Auth("hasRole('ADMIN')")
            fun b(): String = "b"
        }
    ''')
    [ep] = result.entry_points
    assert (ep.method, ep.path) == ("POST", "/b")
    assert ep.middleware == ["spring_security.PreAuthorize"]


def test_aliased_class_level_annotations_propagate():
    # Class-level aliases resolve like method-level ones: `RestController as
    # Rest` marks the framework and `RequestMapping as Map` prefixes every
    # handler route in the class.
    result = _analyze("AliasCls.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.GetMapping
        import org.springframework.web.bind.annotation.RequestMapping as Map
        import org.springframework.web.bind.annotation.RestController as Rest
        @Rest
        @Map("/api")
        class AliasCls {
            @GetMapping("/a")
            fun a(): String = "a"
        }
    ''')
    assert result.frameworks == {"spring"}
    [ep] = result.entry_points
    assert (ep.method, ep.path, ep.handler) == ("GET", "/api/a", "AliasCls.kt::AliasCls.a")


def test_aliased_request_param_keeps_its_location():
    # `_params_of` resolves written annotation names through the imports, so
    # an aliased `@RequestParam` binds like the plain one (item 30).
    result = _analyze("AliasParam.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.GetMapping
        import org.springframework.web.bind.annotation.RequestParam as Param
        class AliasParam {
            @GetMapping("/a")
            fun a(@Param("id") id: String): String = id
        }
    ''')
    [ep] = result.entry_points
    assert [(p.name, p.location) for p in ep.params] == [("id", "query")]


def test_aliased_annotation_emitting_does_not_count_as_lost_in_the_guard():
    # The parse-error guard sweeps markers with the same alias resolution as the
    # entry walk: a line whose aliased marker DID emit must not be reported lost.
    result = _analyze("GuardAlias.kt", '''package com.shop
import org.springframework.web.bind.annotation.GetMapping as Get
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RestController
@RestController
class GuardAlias {
    @Get("/ok")
    fun ok() = 1
    context(_: KaSession)
    @PostMapping("/lost")
    fun lost() = 2
}
''')
    assert result.module.parse_error is not None
    assert "1 entry point not parsed (line 10)" in result.module.parse_error
    assert [e.name for e in result.entry_points] == ["GET /ok"]


def test_parse_error_keeps_surviving_routes_and_names_the_lost_one():   # real trigger: context parameters
    result = _analyze("AController.kt", '''package com.shop
import org.springframework.web.bind.annotation.*
@RestController
class AController {
    @GetMapping("/ok")
    fun ok() = 1
    context(_: KaSession)
    @PostMapping("/lost")
    fun lost() = 2
}
''')
    assert result.module.parse_error.startswith("tree-sitter reported syntax errors; parsed partially")
    assert "1 entry point not parsed (line 8)" in result.module.parse_error
    assert [e.name for e in result.entry_points] == ["GET /ok"]


def test_guard_reports_routes_lost_after_a_when_guard():                # real trigger: `is T if cond ->`
    result = _analyze("BController.kt", '''package com.shop
import org.springframework.web.bind.annotation.*
@RestController
class BController {
    @GetMapping("/ok")
    fun ok() = 1
    fun mid(x: Any, flag: Boolean): Int = when (x) {
        is String if flag -> 1
        else -> 0
    }
    @PostMapping("/lost")
    fun lost() = 2
}
''')
    assert "1 entry point not parsed (line 11)" in result.module.parse_error
    assert [e.name for e in result.entry_points] == ["GET /ok"]


def test_guard_ignores_class_level_mapping():                           # Review Focus 5
    code = '''package com.shop
import org.springframework.web.bind.annotation.*
@RestController
@RequestMapping("/api")
class CController {
    @GetMapping("/ok")
    fun ok() = 1
}
'''
    result = _analyze("CController.kt", code)
    assert result.module.parse_error is None
    assert entry_marker_lines(code) == [6]


def test_replacement_characters_do_not_crash():                          # Review Focus 3
    result = _analyze("D.kt", "package com.shop\nclass D {\n    fun \ufffd() = 1\n    fun ok() = 2\n}\n")
    assert result.module.parse_error is not None
    assert "D.ok" in [f.qualname for f in result.module.functions]


def test_strip_comments_and_markers_units():
    text = "// @GetMapping(\"/no\")\n/* @GetMapping(\"/no\") */\n@RestController\nclass C {\n    @GetMapping(\"/yes\")\n    fun yes() = 1\n}\n"
    assert entry_marker_lines(strip_comments(text)) == [5]


def test_unavailable_kotlin_counts_files_and_notes(tmp_path, monkeypatch):
    from legacy2mcp.analysis.pipeline import run_analysis

    (tmp_path / "A.kt").write_text("class A\n", encoding="utf-8")
    monkeypatch.setattr(kotlin, "available", lambda: False)
    analysis = run_analysis(tmp_path)
    assert analysis.summary.languages["kotlin"].files == 1
    assert analysis.entry_points == []
    assert "1 kotlin file(s) counted but not parsed" in analysis.scan.notes[0]
    assert any("[analyze]" in note for note in analysis.scan.notes)


def test_kotlin_shop_flows():                                       # mirrors tests/test_analysis_java.py:293-311
    from legacy2mcp.analysis.pipeline import run_analysis

    analysis = run_analysis(Path(__file__).parent / "fixtures" / "analyze" / "kotlin_shop")
    assert "spring" in analysis.summary.frameworks and "kotlin" in analysis.summary.languages
    assert analysis.graph.stats["internal_calls"] > 0
    flows = {f.entry_name: f for f in analysis.flows}
    assert {name: f.risk for name, f in flows.items()} == {
        "GET /api/orders": "read_only", "POST /api/orders": "low_risk_write",
        "POST /api/orders/{id}/pay": "high_risk", "DELETE /api/orders/{id}": "high_risk",
        "PUT /api/orders/{id}": "low_risk_write", "job purgeUnpaid": "low_risk_write", "job audit": "low_risk_write"}
    assert any("PaymentService.charge" in step.function for step in flows["POST /api/orders/{id}/pay"].steps)
    assert all(r.where for r in flows["POST /api/orders/{id}/pay"].reasons)   # every reason points at a file:line
    assert all(m.parse_error is None for m in analysis.modules)
    assert analysis.summary.risk == {"read_only": 1, "low_risk_write": 4, "high_risk": 2}


def test_handler_function_params_match_entry_params():
    result = _analyze("OrderController.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class OrderController {
            @GetMapping
            fun list(@RequestParam(name = "status", required = false) status: String?) = 1
            fun helper(x: Int) = x
        }
    ''')
    [ep] = result.entry_points
    fn = _func(result, "OrderController.list")
    assert [(p.name, p.location, p.required) for p in fn.params] == [("status", "query", False)]
    assert [(p.name, p.location, p.required) for p in ep.params] == [("status", "query", False)]
    assert [(p.name, p.location, p.required) for p in _func(result, "OrderController.helper").params] == [("x", None, True)]


def test_bases_include_constructor_invocation_supertypes():
    result = _analyze("Tables.kt", '''
        package com.shop.table
        object OrderTable : IntIdTable("orders") {
            val status = varchar("status", 32)
        }
        interface OrderRepository : JpaRepository<Order, Long> {
            fun findAllByStatus(status: String): List<Order>
        }
    ''')
    bases = {c.name: c.bases for c in result.module.classes}
    assert bases["OrderTable"] == ["IntIdTable"] and bases["OrderRepository"] == ["JpaRepository"]


def test_exposed_evidence_from_declared_table_base():
    result = _analyze("T.kt", '''
        package com.shop
        object T : Table("t") {
            val x = varchar("x", 8)
        }
        class Repo {
            fun add() = T.insert { it[x] = "v" }
        }
    ''')
    assert _effects(result, "Repo.add") == [("db", "write", "T")]


def test_imported_function_call_is_recorded_with_its_import_path():
    result = _analyze("App.kt", '''
        package com.shop
        import org.springframework.boot.runApplication
        class ShopApplication
        fun main(args: Array<String>) {
            runApplication<ShopApplication>(*args)
        }
    ''')
    assert _func(result, "main").calls == ["org.springframework.boot.runApplication"]


def test_constructor_skip_requires_pascal_case_known_type():
    result = _analyze("Holder.kt", '''
        package com.shop
        import com.shop.other.Thing
        class Holder {
            fun a() {
                Thing()
                thing()
                make()
            }
        }
    ''')
    assert _func(result, "Holder.a").calls == ["make", "thing"]


def test_deeply_nested_tree_does_not_raise():
    code = "package com.shop\nclass Deep {\n    fun chain() {\n        val x = a" + ".b()" * 600 + "\n    }\n    fun after() = 1\n}\n"
    result = _analyze("Deep.kt", code)          # must not raise RecursionError
    names = [f.qualname for f in result.module.functions]
    assert "Deep.after" in names
    result2 = _analyze("Lambdas.kt", "package com.shop\nfun f() {\n" + "    run {\n" * 300 + "    }()\n" * 300 + "}\n")
    assert result2.module is not None


def test_deeply_nested_companion_objects_do_not_raise():
    depth = 2_000
    code = (
        "package com.shop\nclass Deep {\n"
        + "    companion object {\n" * depth
        + "    val deep = 1\n"
        + "    }\n" * depth
        + "    fun after() = 1\n}\n"
    )
    result = _analyze("Deep.kt", code)          # must not raise RecursionError
    assert "Deep.after" in [f.qualname for f in result.module.functions]
    assert "Deep" in [c.name for c in result.module.classes]
    # Declarations below the nesting cap are not read, and the file says so.
    assert "declarations nested deeper than 64 levels were not read" in (result.module.parse_error or "")
    assert "(line " in (result.module.parse_error or "")


def test_companions_within_the_cap_are_fully_read():
    depth = 60
    code = (
        "class Deep {\n"
        + "    companion object {\n" * depth
        + "    fun inner() = 1\n"
        + "    }\n" * depth
        + "}\n"
    )
    result = _analyze("Deep.kt", code)
    assert result.module.parse_error is None
    inner = next(f for f in result.module.functions if f.qualname.endswith(".inner"))
    # The innermost function is recorded under its complete qualname, at its
    # own line (line 62: class line + 60 companion lines + 1).
    assert inner.qualname == "Deep." + "Companion." * depth + "inner"
    assert inner.line == depth + 2


def test_deep_nesting_stays_linear():
    # A file of 8,000 nested classes must not cost quadratic time or memory
    # in the qualified names (item 15): the analyzer caps nesting at 64
    # levels, so the bounds hold for any N of this shape.
    import time
    import tracemalloc

    n = 8_000
    code = "package p\n" + "class C {\n" * n + "fun f() {}\n" + "}\n" * n
    tracemalloc.start()
    start = time.monotonic()
    result = _analyze("Deep.kt", code)
    elapsed = time.monotonic() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 1.0, f"nested declarations too slow: {elapsed:.2f}s"
    assert peak < 50 * 1000 * 1000, f"nested declarations peak {peak / 1e6:.0f}MB"
    assert "declarations nested deeper than 64 levels were not read" in (result.module.parse_error or "")


def test_nesting_cap_boundary_is_pinned():
    # 63 enclosing classes: the innermost function sits exactly at the cap
    # and is recorded; 64: it sits one below and is not, with the cap note.
    # No behavior change -- the exact boundary is pinned (item 45).
    for depth, recorded in ((63, True), (64, False)):
        code = "package p\n" + "class C {\n" * depth + "fun f() {}\n" + "}\n" * depth
        result = _analyze("Deep.kt", code)
        inner = [f for f in result.module.functions if f.qualname.endswith(".f")]
        if recorded:
            assert len(inner) == 1
            assert result.module.parse_error is None
        else:
            assert inner == []
            assert "declarations nested deeper than 64 levels were not read" in (
                result.module.parse_error or ""
            )


def test_guard_handles_adversarial_files_quickly():
    import time
    bad_ws = "class A {\n    fun ok() = 1\n}\n" + "fun" + " " * 200_000 + "x\n)"
    bad_markers = "class A {\n    fun ok() = 1\n}\n" + "@GetMapping\n" * 60_000 + ")\n"
    bad_generic = "fun <" * 50_000 + "\n)"
    prefix = "class A {\n    fun ok() = 1\n}\n" + "@GetMapping\n" * 60_000
    # Exactly MAX_FILE_BYTES bytes: the walker still analyzes a file of this
    # size (it only skips files larger than the limit), so the bound must hold
    # for a malformed file at the limit, not only for the smaller cases.
    bad_1mb = prefix + " " * (MAX_FILE_BYTES - len(prefix) - 2) + ")\n"
    assert len(bad_1mb) == MAX_FILE_BYTES
    for i, code in enumerate((bad_ws, bad_markers, bad_generic, bad_1mb)):
        start = time.monotonic()
        result = _analyze(f"Evil{i}.kt", code)
        assert time.monotonic() - start < 10, f"case {i} too slow"
        assert result.module.parse_error is not None


def test_fun_declaration_regex_matches_the_planned_shapes():
    text = "fun name(a: Int) {\n}\nfun <T> generic(x: T) {\n}\nval f = fun(\n}\n"
    assert [m.group(0) for m in _FUN_DECL_RE.finditer(text)] == ["fun name(", "fun <T> generic(", "fun("]


def test_available_survives_a_broken_native_wheel(monkeypatch):
    import tree_sitter_kotlin

    from legacy2mcp.analysis.analyzers import default_analyzers

    def broken() -> Any:
        raise OSError("bad wheel")

    monkeypatch.setattr(tree_sitter_kotlin, "language", broken)
    monkeypatch.setattr(kotlin, "_AVAILABLE", None)
    monkeypatch.setattr(kotlin, "_PARSER", None)
    assert kotlin.available() is False
    assert not any(isinstance(a, kotlin.KotlinAnalyzer) for a in default_analyzers())


def test_generic_receiver_types_are_classified():
    result = _analyze("Gen.kt", '''
        package com.shop
        import org.springframework.data.repository.CrudRepository
        import org.springframework.kafka.core.KafkaTemplate
        class Svc(private val kafka: KafkaTemplate<String, Order>, private val repo: CrudRepository<Order, Long>) {
            fun send(x: Order) = kafka.send("orders", x)
            fun all() = repo.findAll()
            fun put(o: Order) = repo.save(o)
        }
    ''')
    assert _effects(result, "Svc.send") == [("queue", "write", "orders")]
    assert _effects(result, "Svc.all") == [("db", "read", "CrudRepository")]
    assert _effects(result, "Svc.put") == [("db", "write", "CrudRepository")]


def test_extension_receiver_is_in_scope():
    result = _analyze("Ext.kt", '''
        package com.shop
        fun OrderRepository.purge() = deleteAll()
    ''')
    assert _func(result, "purge").calls == ["com.shop.OrderRepository.OrderRepository.deleteAll"]
    assert _effects(result, "purge") == [("db", "write", "OrderRepository")]


def test_this_call_in_extension_function():
    result = _analyze("Retry.kt", '''
        package com.shop
        fun OrderService.retry() {
            charge()
        }
    ''')
    assert _func(result, "retry").calls == ["com.shop.OrderService.OrderService.charge"]


def test_companion_property_declared_after_use():
    result = _analyze("Svc.kt", '''
        package com.shop
        class Svc {
            fun run() = reg.reset()
            companion object {
                val reg = Registry()
            }
        }
    ''')
    assert _func(result, "Svc.run").calls == ["com.shop.Registry.Registry.reset"]


def test_part_header_cookie_param_locations():
    result = _analyze("Up.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class Up {
            @PostMapping("/up")
            fun up(
                @RequestPart("file") f: MultipartFile,
                @RequestHeader("X-Id") h: String,
                @CookieValue("sid") c: String,
            ) = 1
        }
    ''')
    [ep] = result.entry_points
    assert [(p.name, p.location) for p in ep.params] == [
        ("file", "form"), ("X-Id", "header"), ("sid", "cookie"),
    ]


def test_guard_class_level_detection_handles_modifiers_and_multiline_annotations():
    code = (
        "package p\n"
        '@RequestMapping("/api")\n'
        "internal data class Foo {\n"
        '    @GetMapping("/ok")\n'
        "    fun ok() = 1\n"
        "}\n"
    )
    assert entry_marker_lines(code) == [4]
    code2 = (
        '@RequestMapping(\n'
        '    "/api"\n'
        ")\n"
        "class Bar {\n"
        '    @GetMapping("/ok")\n'
        "    fun ok() = 1\n"
        "}\n"
    )
    assert entry_marker_lines(code2) == [5]


def test_entry_marker_lines_modifier_run_stays_linear():
    # The class-modifier lookahead in `entry_marker_lines` walks words by
    # index -- slicing once per modifier word is quadratic (measured 2.1 s at
    # 40,000 words through the parse-error guard, 25.8 s at the 1 MB file
    # cap). The ceiling is 10x the local time -- CI runs slower.
    import time

    text = '@GetMapping("/x")\n' + "public " * 100_000 + "fun f() {}"
    start = time.monotonic()
    markers = entry_marker_lines(strip_comments(text))
    elapsed = time.monotonic() - start
    assert elapsed < 1.5, f"modifier run too slow: {elapsed:.2f}s"
    assert markers == [1]
    # `class_level` is pinned: a mapping directly above a class declaration
    # is excluded, one above a function is counted.
    assert entry_marker_lines(strip_comments('@GetMapping("/x")\ninternal class C {\n}\n')) == []
    assert entry_marker_lines(strip_comments('@GetMapping("/x")\nfun f() {\n}\n')) == [1]
    # A line of nothing but modifiers is not a declaration: counted, no error.
    assert entry_marker_lines(strip_comments('@GetMapping("/x")\npublic\n')) == [1]


def test_companion_short_form_call():
    result = _analyze("Outer.kt", '''
        package com.shop
        object Outer {
            fun declared() {}
            companion object {
                fun m() {}
            }
        }
        class Caller {
            fun go() {
                Outer.m()
                Outer.declared()
            }
        }
    ''')
    assert _func(result, "Caller.go").calls == [
        "com.shop.Outer.Outer.Companion.m",
        "com.shop.Outer.Outer.declared",
    ]


def test_function_and_entry_lines_agree():
    result = _analyze("Lines.kt", '''
        package com.shop
        class C {
            @GetMapping("/x")
            // a stray comment
            fun x() = 1
        }
    ''')
    fn = _func(result, "C.x")
    [ep] = result.entry_points
    assert fn.line == ep.line == 5


def test_guard_other_count_excludes_lost_entries():
    result = _analyze("A.kt", '''package com.shop
import org.springframework.web.bind.annotation.*
@RestController
class A {
    @GetMapping("/ok")
    fun ok() = 1
    context(_: KaSession)
    @PostMapping("/lost")
    fun lost() = 2
    fun gone() = 3
}
''')
    assert "1 entry point not parsed (line 8)" in result.module.parse_error
    assert "; about 1 other declaration not parsed" in result.module.parse_error


def test_kdoc_becomes_docstring():
    result = _analyze("Doc.kt", '''
        package com.shop
        /**
         * Lists orders.
         */
        class C {
            /**
             * Finds orders.
             */
            fun find() = 1
        }
    ''')
    assert _func(result, "C.find").docstring == "Finds orders."
    assert result.module.classes[0].docstring == "Lists orders."


def test_overload_merge_unions_calls_effects_and_call_sites():
    result = _analyze("Svc.kt", '''
        package com.shop
        class Svc(private val repo: OrderRepository) {
            fun save(x: Int): Int = repo.save(x)
            fun save(x: Int, y: Int): Int = repo.saveAll(listOf(x, y))
        }
    ''')
    f = _func(result, "Svc.save")
    assert set(["com.shop.OrderRepository.OrderRepository.save", "com.shop.OrderRepository.OrderRepository.saveAll"]) <= set(f.calls)
    assert [(e.kind, e.op, e.detail) for e in f.side_effects] == [
        ("db", "write", "OrderRepository"),
        ("db", "write", "OrderRepository"),
    ]
    assert f.call_sites.get("com.shop.OrderRepository.OrderRepository.save") == 3
    assert f.call_sites.get("com.shop.OrderRepository.OrderRepository.saveAll") == 4


def test_required_triggers_isolated():
    result = _analyze("Req.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @GetMapping("/a")
            fun a(@RequestParam(required = false) a: String) = 1
            @GetMapping("/b")
            fun b(@RequestParam b: String?) = 2
            @GetMapping("/c")
            fun c(@RequestParam c: String) = 3
        }
    ''')
    eps = {e.name: e for e in result.entry_points}
    assert [(p.name, p.required) for p in eps["GET /a"].params] == [("a", False)]
    assert [(p.name, p.required) for p in eps["GET /b"].params] == [("b", False)]
    assert [(p.name, p.required) for p in eps["GET /c"].params] == [("c", True)]


def test_scope_precedence_innermost_wins():
    result = _analyze("Scope.kt", '''
        package com.shop
        class Consumer(private val repo: A) {
            fun run(repo: B) = repo.fetch()
        }
    ''')
    assert _func(result, "Consumer.run").calls == ["com.shop.B.B.fetch"]


def test_locals_with_declared_and_inferred_types():
    result = _analyze("Locals.kt", '''
        package com.shop
        class B {
            fun go() {}
        }
        class C {
            fun run(a: A) {
                val r = B()
                val s: A = a
                r.go()
                s.jump()
            }
        }
    ''')
    assert _func(result, "C.run").calls == ["com.shop.A.A.jump", "com.shop.B.B.go"]


def test_guard_reports_other_declarations_and_truncates_lines():
    result = _analyze("Many.kt", '''package com.shop
import org.springframework.web.bind.annotation.*
@RestController
class A {
    @GetMapping("/ok")
    fun ok() = 1
    context(_: KaSession)
    @PostMapping("/l1")
    fun l1() = 2
    @PostMapping("/l2")
    fun l2() = 3
    @PostMapping("/l3")
    fun l3() = 4
    @PostMapping("/l4")
    fun l4() = 5
    @PostMapping("/l5")
    fun l5() = 6
    @PostMapping("/l6")
    fun l6() = 7
    @PostMapping("/l7")
    fun l7() = 8
    fun gone() = 9
}
''')
    assert "7 entry points not parsed (lines 8, 10, 12, 14, 16, …)" in result.module.parse_error
    assert "; about 1 other declaration not parsed" in result.module.parse_error


def test_guard_reports_lost_scheduled():
    result = _analyze("Job.kt", '''package com.shop
import org.springframework.scheduling.annotation.Scheduled
@Component
class Job {
    @Scheduled(cron = "0 0 * * * *")
    fun alive() = 1
    context(_: KaSession)
    @Scheduled(cron = "0 0 1 * * *")
    fun gone() = 2
}
''')
    assert "1 entry point not parsed (line 8)" in result.module.parse_error
    assert [e.name for e in result.entry_points] == ["job alive"]


def test_marker_lost_while_function_survives():
    assert lost_entry_lines([7], {8}) == [7]


def test_call_on_call_result_recorded_as_written():
    result = _analyze("Chain.kt", '''
        package com.shop
        class C {
            fun go() = build().save()
        }
    ''')
    calls = _func(result, "C.go").calls
    assert "build().save" in calls and any("()" in c for c in calls)


def test_request_mapping_scalar_and_multiple_methods():
    result = _analyze("M.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @RequestMapping("/one", method = RequestMethod.POST)
            fun one() = 1
            @RequestMapping("/two", method = [RequestMethod.GET, RequestMethod.POST])
            fun two() = 2
        }
    ''')
    assert [e.name for e in result.entry_points] == ["POST /one", "GET /two", "POST /two"]


def test_request_mapping_repeated_and_unknown_methods():
    result = _analyze("M.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @RequestMapping("/dup", method = [RequestMethod.GET, RequestMethod.GET])
            fun dup() = 1
            @RequestMapping("/unk", method = [RequestMethod.FOO])
            fun unk() = 2
            @RequestMapping("/mix", method = [RequestMethod.POST, RequestMethod.FOO, RequestMethod.GET, RequestMethod.POST])
            fun mix() = 3
        }
    ''')
    assert [e.name for e in result.entry_points] == [
        "GET /dup", "ANY /unk", "POST /mix", "GET /mix",
    ]


def test_unknown_method_enum_token_is_not_a_verb():
    # Whole-token match: `GET2` must not yield `GET` (item 20); a list with no
    # known value falls back to ANY.
    result = _analyze("M.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @RequestMapping(path = ["/y"], method = [RequestMethod.GET2])
            fun y(): String = "y"
        }
    ''')
    [ep] = result.entry_points
    assert (ep.method, ep.path) == ("ANY", "/y")


def test_comment_inside_method_list_contributes_nothing():
    result = _analyze("M.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @RequestMapping(path = ["/y"], method = [RequestMethod.GET /* POST */])
            fun y(): String = "y"
        }
    ''')
    assert [e.method for e in result.entry_points] == ["GET"]


def test_string_literal_in_method_list_is_not_an_enum_reference():
    # `method = ["RequestMethod.GET"]` is a string, not an enum reference
    # (item 42): the verb scan sees code tokens only, so no GET is invented
    # and a list holding none falls back to ANY.
    result = _analyze("M.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @RequestMapping(path = ["/y"], method = ["RequestMethod.GET"])
            fun y(): String = "y"
        }
    ''')
    assert [(e.method, e.path) for e in result.entry_points] == [("ANY", "/y")]


def test_whitespace_around_dot_in_method_list_still_matches():
    # A comment between `RequestMethod` and `GET` leaves whitespace behind
    # (item 42): the verb scan allows whitespace around the `.` so the real
    # enum reference is not lost.
    result = _analyze("M.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @RequestMapping(path = ["/y"], method = [RequestMethod /* note */ . GET])
            fun y(): String = "y"
        }
    ''')
    assert [(e.method, e.path) for e in result.entry_points] == [("GET", "/y")]


def test_path_precedence_over_value():
    result = _analyze("P.kt", '''
        package com.shop
        import org.springframework.web.bind.annotation.*
        @RestController
        class C {
            @GetMapping(path = "/p", value = "/v")
            fun p() = 1
        }
    ''')
    assert [e.name for e in result.entry_points] == ["GET /p"]


def test_webclient_rabbittemplate_and_stripe_wildcard():
    result = _analyze("Out.kt", '''
        package com.shop
        import com.stripe.model.*
        import org.springframework.amqp.rabbit.core.RabbitTemplate
        import org.springframework.web.client.WebClient
        class Out(private val web: WebClient, private val rabbit: RabbitTemplate) {
            fun post(x: String) = web.post().body(x)
            fun queue(x: String) = rabbit.send("q", x)
            fun pay() = Charge.create(mapOf())
        }
    ''')
    assert _effects(result, "Out.post") == [("http_out", "write", "")]
    assert _effects(result, "Out.queue") == [("queue", "write", "q")]
    assert _effects(result, "Out.pay") == [("payment", "write", "Charge")]


def test_exposed_evidence_does_not_apply_to_unknown_variables():
    result = _analyze("NoEv.kt", '''
        package com.shop
        import org.jetbrains.exposed.sql.update
        class C {
            fun f(x: Any) = x.update { }
        }
    ''')
    assert _effects(result, "C.f") == []


def test_receiver_qualified_generic_call_is_recorded_and_classified():
    # tree-sitter-kotlin 1.1.0 parses a generic call on a receiver
    # (`repo.saveAll<Order>(…)`) as a comparison; the analyzer recovers that
    # shape, so the call is recorded and the classifier sees it (db write).
    result = _analyze("Repo.kt", '''
        package com.shop
        class Svc(private val repo: OrderRepository) {
            fun go(x: Order) = repo.saveAll<Order>(listOf(x))
        }
    ''')
    calls = _func(result, "Svc.go").calls
    assert "com.shop.OrderRepository.OrderRepository.saveAll" in calls
    assert ("db", "write", "OrderRepository") in _effects(result, "Svc.go")


def test_bare_generic_call_without_import_is_recorded_as_written():
    result = _analyze("Persist.kt", '''
        package com.shop
        class Svc {
            fun go(x: Order) = persistAll<Order>(listOf(x))
        }
    ''')
    assert "persistAll" in _func(result, "Svc.go").calls


def test_generic_call_sql_argument_is_classified():
    # The recovered call reads its argument from the bare parenthesized
    # expression the mis-parse leaves behind, so a SQL-shaped string argument
    # yields the same effect as the plain call (item 32).
    result = _analyze("Sql.kt", '''
        package com.shop
        class Svc(private val sqlRunner: SqlRunner) {
            fun generic() { sqlRunner.query<Int>("DELETE FROM orders") }
            fun plain() { sqlRunner.query("DELETE FROM orders") }
        }
    ''')
    assert "com.shop.SqlRunner.SqlRunner.query" in _func(result, "Svc.generic").calls
    assert _effects(result, "Svc.generic") == [("db", "write", "orders")]
    assert _effects(result, "Svc.plain") == [("db", "write", "orders")]


def test_real_comparison_is_not_a_generic_call():
    # The right operand of `>` must be a parenthesized expression for the
    # comparison-shaped mis-parse to count as a generic call; `item.remove
    # < x > y` is a real comparison and records nothing (item 17).
    result = _analyze("Cmp.kt", '''
        package com.shop
        class C(private val item: Item) {
            fun f(x: Int, y: Int): Boolean {
                return item.remove < x > y
            }
        }
    ''')
    assert _func(result, "C.f").calls == []
    assert _effects(result, "C.f") == []


def test_generic_call_spread_over_lines_is_still_recovered():
    # Whitespace and newlines between the tokens do not matter: the mis-parse
    # shape (callee < Type > ( args )) is recovered across line breaks too.
    result = _analyze("Lines.kt", '''
        package com.shop
        class Svc(private val repo: OrderRepository) {
            fun go(x: Order) = repo.saveAll<Order>
                (listOf(x))
        }
    ''')
    assert "com.shop.OrderRepository.OrderRepository.saveAll" in _func(result, "Svc.go").calls
    assert ("db", "write", "OrderRepository") in _effects(result, "Svc.go")


def test_inferred_local_with_unknown_type_as_receiver():
    result = _analyze("S.kt", '''
        package com.shop
        class A {
            fun f() {
                val s = "hello"
                s.trim()
            }
        }
    ''')
    assert _func(result, "A.f").calls == ["s.trim"]
    assert _effects(result, "A.f") == []


def test_call_result_as_receiver_does_not_crash():
    result = _analyze("X.kt", '''
        package com.shop
        class A(private val repo: OrderRepository) {
            fun f() {
                val x = repo.find(1)
                x.touch()
            }
        }
    ''')
    assert "x.touch" in _func(result, "A.f").calls


def test_nested_block_comment_in_receiver_still_resolves():
    # Kotlin block comments nest: one left-to-right scan strips every
    # level, so the receiver keeps its identifier path and the effect
    # survives (item 19).
    result = _analyze("N.kt", '''
        package com.shop
        class C(private val orders: OrderRepository) {
            fun a(o: Order) {
                orders /* a /* b */ c */ .save(o)
            }
        }
    ''')
    assert "com.shop.OrderRepository.OrderRepository.save" in _func(result, "C.a").calls
    assert _effects(result, "C.a") == [("db", "write", "OrderRepository")]


def test_line_comment_rule_spares_strings_in_a_receiver():
    # `//` inside a string literal is not a comment (item 29): the receiver
    # keeps its URL and the call is recorded whole.
    result = _analyze("Cache.kt", '''
        package com.shop
        class C(private val cache: Cache) {
            fun f() {
                cache["https://api.example.com"].evict()
            }
        }
    ''')
    assert _func(result, "C.f").calls == ['cache["https://api.example.com"].evict']


def test_block_comment_inside_a_string_in_a_receiver_is_kept():
    # `/* … */` inside a string literal is literal text, like `//` (item 42):
    # the receiver keeps the string contents whole.
    result = _analyze("Cache.kt", '''
        package com.shop
        class C(private val cache: Cache) {
            fun f() {
                cache["/* keep */"].evict()
            }
        }
    ''')
    assert _func(result, "C.f").calls == ['cache["/* keep */"].evict']


def test_call_result_after_this_is_not_a_member_lookup():
    # A receiver containing `(` is a call result: recorded as written, with no
    # property lookup of `build()` on the class chain (item 19).
    result = _analyze("B.kt", '''
        package com.shop
        class C(private val build: OrderRepository, private val orders: OrderRepository) {
            fun b(o: Order) {
                this.build().save(o)
            }
        }
    ''')
    assert "this.build().save" in _func(result, "C.b").calls
    assert _effects(result, "C.b") == []


def test_lone_surrogate_does_not_crash():
    result = _analyze("S.kt", "fun a() = 1\n\ud800\nfun b() = 2\n")
    names = [f.qualname for f in result.module.functions]
    assert "a" in names and "b" in names
    assert result.module.parse_error is not None


def test_leading_bom_is_ignored():
    result = _analyze("Bom.kt", "\ufeffpackage com.shop\n\nclass B {\n    fun ok() = 1\n}\n")
    assert result.module.parse_error is None
    assert _func(result, "B.ok").line == 4


def test_long_call_chain_is_linear():
    import time

    code = "package com.shop\nclass Deep {\n    fun chain() {\n        val x = a" + ".b()" * 20_000 + "\n    }\n}\n"
    start = time.monotonic()
    result = _analyze("Deep.kt", code)
    assert time.monotonic() - start < 5, "long chain too slow"
    assert all(len(c) <= 120 for f in result.module.functions for c in f.calls)


def test_receiver_text_fast_path_skips_the_stripping_passes():
    # `_receiver_text` runs once per recorded call; the comment-stripping and
    # whitespace passes cost ~30x the rest on comment-free, single-line
    # receivers (item 35). Text with no `/` must not reach the stripper at
    # all -- counted, not timed (item 47) -- and text with `/` still uses it.
    calls = {"n": 0}
    original = kotlin._strip_comments_text

    def counting(text: str) -> str:
        calls["n"] += 1
        return original(text)

    kotlin._strip_comments_text = counting
    try:
        assert kotlin._receiver_text("orders.save(o)") == "orders.save(o)"
        assert kotlin._receiver_text("a.b.c.") == "a.b.c"
        raw = "a" + ".b" * 100  # no `/`, no whitespace
        for _ in range(1_000):
            kotlin._receiver_text(raw)
        assert calls["n"] == 0, "comment-free receiver reached the stripper"
        assert kotlin._receiver_text("orders /* c */ .save(o)") == "orders.save(o)"
        assert calls["n"] == 1, "receiver with a comment must use the stripper"
    finally:
        kotlin._strip_comments_text = original


def test_char_literal_quote_does_not_open_a_string_in_a_receiver():
    # A `'"'` char literal must not flip the string tracker (item 49): the
    # comment after it is still a comment and the receiver keeps its path.
    assert kotlin._receiver_text("q['\"'] /* c */ .f") == "q['\"'].f"


def test_overload_merging_is_linear():
    import time

    overloads = "".join(
        "    fun go(p%d: Int) {\n" % i + "".join("        g%d_%d()\n" % (i, j) for j in range(20)) + "    }\n"
        for i in range(2_000)
    )
    code = "package com.shop\nclass C {\n" + overloads + "}\n"
    start = time.monotonic()
    result = _analyze("Overloads.kt", code)
    assert time.monotonic() - start < 3, "overload merging too slow"
    assert len(_func(result, "C.go").calls) == 40_000


def test_long_import_alias_has_one_capped_detail():
    # An import alias to a long type name: the simple name is computed once
    # per import and shared, and every effect's detail is capped (item 16) --
    # the alias rows must cost like the spelled-out rows, not 10x more.
    name = "R" * 79_990 + "Repository"
    code = (
        "package p\n"
        f"import a.{name} as R\n"
        "class C(private val r: R) {\n"
        "    fun f() {\n"
        "        r.save(1); r.save(2); r.save(3)\n"
        "    }\n"
        "}\n"
    )
    result = _analyze("C.kt", code)
    effects = _func(result, "C.f").side_effects
    assert len(effects) == 3
    assert all(len(e.detail) <= 120 and e.detail.endswith("…") for e in effects)
    assert len({e.detail for e in effects}) == 1
    # The call is capped the same way and recorded as written (never the
    # unresolvable module-qualified 80k string).
    assert _func(result, "C.f").calls == ["r.save"]


def test_long_class_name_has_one_capped_call_display():
    # A member extension in a class whose name is 20,000 characters: every
    # bare call used to rebuild `f"{enclosing}.{method}"` for its effect,
    # 800 x 20,010 chars (item 39). The display text is capped like
    # `detail`, and the long string is never built when it would be
    # truncated.
    name = "C" * 20_000
    code = (
        f"class {name} {{\n"
        "    fun OrderRepository.purge() {\n"
        "        " + "deleteAll(); " * 800 + "\n"
        "    }\n"
        "}\n"
    )
    result = _analyze("C.kt", code)
    # Past `_QUALNAME_PREFIX_CAP` the member's qualname is bounded (item
    # 50): the prefix is cut to the cap with a `…` marker, the member name
    # kept as its own trailing segment.
    effects = _func(result, "C" * kotlin._QUALNAME_PREFIX_CAP + "….purge").side_effects
    assert len(effects) == 800
    assert all(len(e.call) <= 120 and e.call.endswith("…") for e in effects)
    # Nothing else changes: the classified effect is untouched.
    assert all(
        (e.kind, e.op, e.detail, e.verb) == ("db", "write", "OrderRepository", "deleteAll")
        for e in effects
    )


def test_display_call_truncation_keeps_part_of_the_method():
    # `_display_call`'s middle branch used to keep none of the method name
    # when the prefix filled the room (len(prefix) == 118 -> `prefix.…`):
    # the truncated form now always keeps at least one character of it
    # (item 55). A bare member call with a SQL-looking argument displays
    # through the enclosing class, so the shape is observable.
    name = "C" * 118
    code = (
        f"class {name} {{\n"
        "    fun execute(sql: String) = sql\n"
        "    fun f() {\n"
        "        execute(\"DELETE FROM orders\")\n"
        "    }\n"
        "}\n"
    )
    result = _analyze("C.kt", code)
    effects = _func(result, f"{name}.f").side_effects
    assert len(effects) == 1
    assert effects[0].call == name[: kotlin._CALL_NAME_CAP - 3] + ".e…"
    assert len(effects[0].call) == kotlin._CALL_NAME_CAP


def test_long_type_reference_is_resolved_once_per_file():
    # `_type_module`/`_type_fqn` re-split the type text on every call: a
    # 200,000-character type with 2,000 calls took 3.4 s, and a 1 MB file of
    # this shape about three minutes (item 43). The derived classifier facts
    # are memoized per file keyed by the type text, and the declaration walks
    # do not descend into a type reference's identifier list.
    import time

    long_type = "a." * 99_998 + "Foo"
    code = (
        "class C(private val x: " + long_type + ") {\n"
        "    fun f() {\n"
        "        " + "x.save(1); " * 2_000 + "\n"
        "    }\n"
        "}\n"
    )
    # Deterministic pin: the 2,000-call file resolves the type text once,
    # not once per call (the pre-fix code called it 2,000+ times).
    counts = {"module": 0, "fqn": 0}
    original = (kotlin._type_module, kotlin._type_fqn)

    def count_module(*args, **kwargs):
        counts["module"] += 1
        return original[0](*args, **kwargs)

    def count_fqn(*args, **kwargs):
        counts["fqn"] += 1
        return original[1](*args, **kwargs)

    kotlin._type_module = count_module
    kotlin._type_fqn = count_fqn
    try:
        result = _analyze("C.kt", code)
    finally:
        kotlin._type_module, kotlin._type_fqn = original
    assert counts == {"module": 1, "fqn": 1}
    assert _func(result, "C.f").calls == ["x.save"]

    # Bound: with the memo, the whole 1 MB shape stays around its parse cost
    # (measured ~0.15 s / ~0.85 s here; the pre-fix pair measured 3.4 s and ~
    # three minutes at the 200k x 2,000 size alone). Ceilings are at least
    # 9x the local time -- CI runs slower (item 54) -- while the broken
    # implementations took minutes to hours, so the regressions stay pinned.
    for tlen, n, ceiling in ((200_000, 2_000, 1.0), (500_000, 45_000, 8.0)):
        code = (
            "class C(private val x: " + "a." * (tlen // 2 - 2) + "Foo) {\n"
            "    fun f() {\n"
            "        " + "x.save(1); " * n + "\n"
            "    }\n"
            "}\n"
        )
        start = time.monotonic()
        result = _analyze("C.kt", code)
        elapsed = time.monotonic() - start
        assert elapsed < ceiling, f"type {tlen} x {n} calls too slow: {elapsed:.2f}s"
        assert _func(result, "C.f").calls == ["x.save"]


def test_long_url_details_stay_whole_and_distinct():
    # Literal-derived details (a URL, a queue topic, a table name parsed out
    # of SQL) are resource labels: rules key on `detail.startswith("/")` and
    # the graph labels resources by `detail`, so two URLs sharing their first
    # 119 characters must stay two distinct, whole details (item 44). Only
    # type-name-derived details are capped.
    base = "https://api.example.com/v1/" + "a" * 100
    assert len(base) + 4 > 120  # the case only exists past the cap
    code = (
        "package com.shop\n"
        "import org.springframework.web.client.RestTemplate\n"
        "class C(private val rest: RestTemplate) {\n"
        "    fun f() {\n"
        f'        rest.getForObject("{base}/one", String::class.java)\n'
        f'        rest.getForObject("{base}/two", String::class.java)\n'
        "    }\n"
        "}\n"
    )
    result = _analyze("C.kt", code)
    effects = _func(result, "C.f").side_effects
    assert [(e.kind, e.op) for e in effects] == [
        ("http_out", "read"),
        ("http_out", "read"),
    ]
    assert effects[0].detail == base + "/one"
    assert effects[1].detail == base + "/two"


def test_long_import_alias_peak_is_bounded():
    import time
    import tracemalloc

    name = "R" * 79_990 + "Repository"
    calls = "; ".join(f"r.save({i})" for i in range(800))
    code = (
        "package p\n"
        f"import a.{name} as R\n"
        "class C(private val r: R) {\n"
        f"    fun f() {{\n        {calls}\n    }}\n"
        "}\n"
    )
    tracemalloc.start()
    start = time.monotonic()
    result = _analyze("C.kt", code)
    elapsed = time.monotonic() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 5, f"long alias too slow: {elapsed:.2f}s"
    # Before the per-file simple-name cache and the detail cap, 800 effects
    # each retained their own 80k-char string (tens of MB); now they share
    # one capped one.
    assert peak < 10 * 1000 * 1000, f"long alias peak {peak / 1e6:.0f}MB"
    assert all(
        len(e.detail) <= 120 for f in result.module.functions for e in f.side_effects
    )


def test_long_class_qualname_peak_is_bounded():
    # A class whose name is 80,000 characters with 200 mapped members (item
    # 50): `qualname = prefix + name` copied the prefix into every member's
    # Function record and every entry point's handler built from it -- 34 MB
    # peak here. Past `_QUALNAME_PREFIX_CAP` the member qualname is bounded,
    # with the length check made before the string is built.
    import time
    import tracemalloc

    name = "C" * 80_000
    members = "".join(
        f'    @GetMapping("/x{i}")\n    fun f{i}() {{}}\n' for i in range(200)
    )
    code = f"class {name} {{\n{members}}}\n"
    tracemalloc.start()
    start = time.monotonic()
    result = _analyze("C.kt", code)
    elapsed = time.monotonic() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 8, f"long class too slow: {elapsed:.2f}s"
    assert peak < 10 * 1000 * 1000, f"long class peak {peak / 1e6:.0f}MB"
    # Members stay distinct through their own names, and no retained string
    # repeats the prefix: qualnames and handlers are bounded.
    qualnames = [f.qualname for f in result.module.functions]
    assert len(qualnames) == 200
    assert len(set(qualnames)) == 200
    assert qualnames[0] == "C" * kotlin._QUALNAME_PREFIX_CAP + "….f0"
    assert all(len(q) <= kotlin._QUALNAME_PREFIX_CAP + 12 for q in qualnames)
    handlers = [e.handler for e in result.entry_points]
    assert len(handlers) == 200
    assert len(set(handlers)) == 200
    assert all(len(h) <= kotlin._QUALNAME_PREFIX_CAP + 20 for h in handlers)


def test_nested_block_comment_in_method_spec_stays_linear():
    # Nested block comments inside `method = […]`: one left-to-right scan
    # strips every nesting level, with identical results; the pre-fix
    # stripper substituted the innermost pair once per level, which cost
    # quadratic time (depth 1600 took 0.8 s; a 1 MB file would have taken
    # hours -- item 37). Ceiling at least 9x the local time for CI (item 54).
    import time

    for depth, ceiling in ((1600, 0.5), (100_000, 6.0)):
        code = (
            'package p\n@RestController\nclass C {\n'
            '    @RequestMapping(path = ["/x"], method = [RequestMethod.GET '
            + "/* " * depth + "*/" * depth + '])\n'
            '    fun x(): String = "x"\n}\n'
        )
        start = time.monotonic()
        result = _analyze("C.kt", code)
        elapsed = time.monotonic() - start
        assert elapsed < ceiling, f"depth {depth} too slow: {elapsed:.2f}s"
        assert [(e.method, e.path) for e in result.entry_points] == [("GET", "/x")]


def test_rejected_annotation_chain_stays_linear():
    # An annotation chain whose terminal matches no recovered shape: the
    # type scan and the declaration walk each re-classified every chain
    # suffix (N=5000 took 6 s; a 1 MB file would take hours -- item 38).
    # Each chain is classified once at its head; the safety net still names
    # the unrecovered declaration, once.
    import time

    for n, ceiling in ((5_000, 1.0), (50_000, 8.0)):
        code = "val a = 1\n// c\n" + "@A " * n + "class C unknown {\n    fun f() {}\n}\n"
        start = time.monotonic()
        result = _analyze("C.kt", code)
        elapsed = time.monotonic() - start
        assert elapsed < ceiling, f"N={n} too slow: {elapsed:.2f}s"
        assert "1 declaration not parsed (line 3)" in (result.module.parse_error or "")
        assert result.module.classes == []

    # Deterministic count pin (item 38, like the type-memo pin in
    # `test_long_type_reference_is_resolved_once_per_file`): the file has
    # one chain head, and `_wrapped_class` runs exactly once per pass that
    # classifies chains -- the module-name pass, the type scan and the
    # declaration walk: three calls total, independent of N. The pre-fix
    # walk called it once per chain suffix (N times here).
    counts = {"n": 0}
    original = kotlin._wrapped_class

    def counting(node: Any) -> Any:
        counts["n"] += 1
        return original(node)

    kotlin._wrapped_class = counting
    try:
        result = _analyze(
            "C.kt", "val a = 1\n// c\n" + "@A " * 5_000 + "class C unknown {\n    fun f() {}\n}\n"
        )
    finally:
        kotlin._wrapped_class = original
    assert counts["n"] == 3, counts["n"]
    assert "1 declaration not parsed (line 3)" in (result.module.parse_error or "")


def test_sql_literal_only_counts_for_sql_executing_calls():
    result = _analyze("Sql.kt", '''
        package com.shop
        import org.springframework.jdbc.core.JdbcTemplate
        class A(private val jdbc: JdbcTemplate) {
            fun log() = println("DELETE FROM orders")
            fun clear() = jdbc.update("delete from audit_log")
        }
    ''')
    assert _effects(result, "A.log") == []
    assert _effects(result, "A.clear") == [("db", "write", "audit_log")]


def test_sql_literal_gate_keys_on_the_resolved_type_name():
    # The gate reads the resolved simple type name, so an import alias and
    # the plain name behave identically -- and a non-repository type still
    # counts as print noise (item 28).
    result = _analyze("Repos.kt", '''
        package com.shop
        import com.shop.repository.OrderRepository as Orders
        class A(private val repo: Orders) {
            fun f() { repo.log("DELETE FROM orders") }
        }
        class B(private val repo: OrderRepository) {
            fun f() { repo.log("DELETE FROM orders") }
        }
        class C(private val service: OrderService) {
            fun f() { service.log("DELETE FROM orders") }
        }
    ''')
    assert _effects(result, "A.f") == [("db", "write", "orders")]
    assert _effects(result, "B.f") == [("db", "write", "orders")]
    assert _effects(result, "C.f") == []


def test_file_declared_type_shadows_known_client_type():
    result = _analyze("Shadow.kt", '''
        package com.shop
        class HttpClient {
            fun get() = 1
        }
        class Client(private val client: HttpClient) {
            fun fetch() = client.get()
        }
    ''')
    assert _effects(result, "Client.fetch") == []


def test_markers_inside_strings_are_not_reported():
    code = 'val s = """\n@GetMapping("/not-a-route")\n"""\nval t = "@GetMapping(\\"/also-no\\")"\n'
    stripped = strip_noncode(code)
    assert entry_marker_lines(stripped) == []
    assert "GetMapping" not in stripped


def test_guard_names_fully_qualified_lost_route():
    result = _analyze("Fq.kt", '''package com.shop
import org.springframework.web.bind.annotation.*
@RestController
class BController {
    @GetMapping("/ok")
    fun ok() = 1
    fun mid(x: Any, flag: Boolean): Int = when (x) {
        is String if flag -> 1
        else -> 0
    }

    @org.springframework.web.bind.annotation.PostMapping("/lost")
    fun lost() = 2
}
''')
    assert "1 entry point not parsed (line 12)" in result.module.parse_error


def test_guard_reports_non_ascii_alias_under_parse_error():
    # The marker regex uses the same Unicode `\w` identifier rule as the AST
    # path, so a lost entry point marked with a non-ASCII alias is reported by
    # the guard after a parse error (item 18).
    result = _analyze("U.kt", '''package com.shop
import org.springframework.web.bind.annotation.GetMapping as Öffnung
import org.springframework.web.bind.annotation.GetMapping
@RestController
class UController {
    @GetMapping("/ok")
    fun ok() = 1

    @Öffnung("/lost")
    fun lost(x: Any, flag: Boolean): Int = when (x) {
        is String if flag -> 1
        else -> 0
    }
}
''')
    assert result.module.parse_error is not None
    # The marker at line 9 was found only because the guard regex matches the
    # non-ASCII alias; its `fun` line is the lost declaration named below.
    assert "1 entry point not parsed (line 9)" in result.module.parse_error


def test_guard_reports_a_lost_marker_spelled_with_the_alias():
    # Item 10's guard half: under a parse error, a lost entry point whose
    # marker is an import alias is found and named by line, like a plain one.
    result = _analyze("AliasLost.kt", '''package com.shop
import org.springframework.web.bind.annotation.GetMapping as Get
import org.springframework.web.bind.annotation.RestController
@RestController
class AliasLost {
    @Get("/ok")
    fun ok() = 1
    context(_: KaSession)
    @Get("/lost")
    fun lost() = 2
}
''')
    assert result.module.parse_error is not None
    assert "1 entry point not parsed (line 9)" in result.module.parse_error
    assert [e.name for e in result.entry_points] == ["GET /ok"]


def test_orphaned_class_annotations_are_adopted():
    result = _analyze("PetController.kt", '''
        package com.shop
        private const val VIEWS = "pets/form"

        /** Form views. */
        @Controller
        @RequestMapping("/owners/{ownerId}")
        class PetController(private val pets: PetRepository) {
            @GetMapping("/pets/new")
            fun initCreationForm() = 1
        }
    ''')
    assert "GET /owners/{ownerId}/pets/new" in [e.name for e in result.entry_points]
    assert "spring" in result.frameworks


def test_orphaned_class_security_propagates():
    result = _analyze("Admin.kt", '''
        package com.shop
        private const val X = 1

        @PreAuthorize("hasRole('ADMIN')")
        @RestController
        class Admin {
            @GetMapping("/x")
            fun x() = 1
        }
    ''')
    assert result.entry_points[0].middleware == ["spring_security.PreAuthorize"]


def test_top_level_function_annotations_take_the_normal_path():
    # A top-level multi-annotation `fun` keeps its `modifiers` node and emits
    # the entry through the normal path -- this pins that the `adopted`
    # fallback is not what usually handles functions. (A real function-level
    # orphan exists only inside a class body the grammar wrapped in an
    # expression; `test_class_wrapped_in_expression_is_treated_as_a_class`
    # covers that one.)
    result = _analyze("Job.kt", '''
        package com.shop
        fun first() = 1

        /** Nightly. */
        @Transactional
        @Scheduled(cron = "0 0 * * * *")
        fun job() = 2
    ''')
    [ep] = result.entry_points
    assert (ep.kind, ep.name) == ("scheduled_job", "job job")
    # The KDoc stays on the modifiers: the normal path, not adoption.
    assert _func(result, "job").docstring == "Nightly."


def test_class_wrapped_in_expression_is_treated_as_a_class():
    # Grammar quirk: after a top-level `const`/comment boundary, a two-
    # annotation class group can wrap the whole `class Ctl { … }` in an
    # `infix_expression` inside the annotation expression, dropping the class
    # and promoting its members to top level. The analyzer treats that shape
    # as the class declaration it is: the annotations are its modifiers and
    # the lambda literal is its class body. The method annotation inside the
    # body is a real function-level orphan and is adopted from there.
    result = _analyze("Ctl.kt", '''
        package p
        const val X = 1
        // header comment
        @Controller
        @RequestMapping("/api")
        class Ctl {
            @GetMapping("/a")
            fun a(): String = "a"
        }
        const val Y = 1
        // header comment
        @RestController
        @RequestMapping("/api2")
        class Ctl2 {
            @GetMapping("/b")
            fun b(): String = "b"
        }
    ''')
    assert result.module.parse_error is None
    assert [c.name for c in result.module.classes] == ["Ctl", "Ctl2"]
    assert [f.qualname for f in result.module.functions] == ["Ctl.a", "Ctl2.b"]
    routes = [(e.method, e.path, e.handler) for e in result.entry_points]
    assert routes == [
        ("GET", "/api/a", "Ctl.kt::Ctl.a"),
        ("GET", "/api2/b", "Ctl.kt::Ctl2.b"),
    ]
    assert result.frameworks == {"spring"}


@pytest.mark.parametrize("decl", [
    "internal class Ctl", "private class Ctl", "abstract class Ctl", "open class Ctl",
    "enum class Ctl", "sealed class Ctl", "interface Ctl",
    # Detached spellings (item 34): with a primary constructor the grammar
    # parks the annotations in an expression beside a normal class_declaration
    # that keeps its own `modifiers` (the bare keyword); the class-level
    # annotations must still be adopted for its route.
    "data class Ctl(val x: Int)", "internal class Ctl(private val orders: OrderRepository)",
])
def test_wrapped_class_spelling_variants_are_recovered(decl: str):
    # A modifier or the `interface` keyword in the wrapped position must not
    # make the class vanish (item 27); the modifier+constructor spellings
    # must not lose the adopted route either (item 34): every spelling is
    # recovered like the plain one -- class, member function and the
    # `/api`-prefixed route.
    result = _analyze("Ctl.kt", f'''
        package p
        const val X = 1
        // header comment
        /** Ctl docs. */
        @Controller
        @RequestMapping("/api")
        {decl} {{
            @GetMapping("/a")
            fun a(): String = "a"
        }}
        const val Y = 1
        // header comment
        @RestController
        @RequestMapping("/api2")
        class Ctl2 {{
            @GetMapping("/b")
            fun b(): String = "b"
        }}
    ''')
    assert result.module.parse_error is None
    cls = next(c for c in result.module.classes if c.name == "Ctl")
    if "(" not in decl:  # the wrapped shape carries the KDoc; the detached one parks it outside the class node
        assert cls.docstring == "Ctl docs."
    assert "Ctl.a" in [f.qualname for f in result.module.functions]
    routes = [(e.method, e.path, e.handler) for e in result.entry_points]
    assert ("GET", "/api/a", "Ctl.kt::Ctl.a") in routes
    assert ("GET", "/api2/b", "Ctl.kt::Ctl2.b") in routes


def test_unrecoverable_wrapped_declaration_is_named_in_parse_error():
    # Safety net (item 27): a declaration the parser swallowed into an
    # annotation expression and that matches no recovered shape still names
    # its line in `parse_error` instead of vanishing silently.
    result = _analyze("Ctl.kt", '''
        package p
        const val X = 1
        // header comment
        @Controller
        @RequestMapping("/api")
        class Ctl unknown {
            @GetMapping("/a")
            fun a(): String = "a"
        }
    ''')
    assert "1 declaration not parsed (line 6)" in (result.module.parse_error or "")


def test_modifier_led_unrecovered_terminal_is_named_in_parse_error():
    # The plain `class C unknown { … }` terminal is reported (item 27). A
    # modifier-led spelling (`internal class C unknown { … }`) groups the
    # modifier, the keyword and the name into an inner infix expression and
    # used to slip past the safety net (item 41): reported by line like the
    # others.
    result = _analyze("Ctl.kt", '''
        val anchor = 1
        // c
        @Controller
        @RequestMapping("/api")
        internal class C unknown { @GetMapping("/x") fun x() = 1 }
    ''')
    assert "1 declaration not parsed (line 5)" in (result.module.parse_error or "")


@pytest.mark.parametrize("decl", ["internal data class", "private open class"])
def test_multi_modifier_unrecovered_terminal_is_named_in_parse_error(decl):
    # Two modifiers group along the terminal's left spine -- flat for two
    # (`internal data class`), nested for three -- and used to slip past
    # the safety net silently (item 51): reported by line like the other
    # spellings.
    result = _analyze("Ctl.kt", f'''
        val anchor = 1
        // c
        @Controller
        @RequestMapping("/api")
        {decl} C unknown {{ @GetMapping("/x") fun x() = 1 }}
    ''')
    assert "1 declaration not parsed (line 5)" in (result.module.parse_error or "")


def test_property_between_group_and_class_breaks_adoption():
    # A pending group is adopted only by the declaration that follows it
    # directly (comments may sit between -- item 40): `val fence` between
    # the stale group and the class clears the group, so the class keeps no
    # `/stale` route prefix.
    result = _analyze("Fence.kt", '''
        val anchor = 1
        // boundary
        @Controller
        @RequestMapping("/stale");
        val fence = 1
        internal class C(val n: Int) {
            @GetMapping("/ok")
            fun ok() = 1
        }
    ''')
    assert [(e.method, e.path) for e in result.entry_points] == [("GET", "/ok")]
    assert result.module.parse_error is None


def test_parser_error_between_group_and_class_keeps_adoption():
    # An ERROR node is parser debris on a broken file, not an unrelated
    # declaration (item 52): it must not clear a pending group whose class
    # follows it, or the class silently loses its `/stale` route prefix.
    # The root here holds [annotated_expression(group), line_comment,
    # ERROR(`= )`), class_declaration] -- the comment is tolerated, so the
    # ERROR is the first sibling that used to break the group's adjacency
    # (verified against the real tree).
    result = _analyze("Err.kt", '''
        val anchor = 1
        @Controller
        @RequestMapping("/stale")
        // boundary comment
        = )
        class C {
            @GetMapping("/ok")
            fun ok() = 1
        }
    ''')
    assert [(e.method, e.path) for e in result.entry_points] == [("GET", "/stale/ok")]


def test_bodyless_wrapped_classes_are_recovered():
    # Real-file shape (okhttp GraalSvm.kt, item 36): body-less `class Target…`
    # declarations under two annotations each. The grammar nests the whole
    # rest of the file inside one annotation-expression chain whose terminal
    # is `infix_expression(class, Name, …)`; every spelling is recovered as
    # an empty class, the chain's trailing declarations are processed
    # normally, and no parse-error note is needed.
    result = _analyze("GraalSvm.kt", '''
        package okhttp3.internal.graal

        import org.graalvm.nativeimage.hosted.TargetClass

        // generated boundary comment
        @TargetClass(okhttp3.internal.platform.BouncyCastlePlatform::class)
        @Delete
        class TargetDeleteAccount

        @TargetClass(okhttp3.internal.platform.ConscryptPlatform::class)
        @Delete
        class TargetPutAccount

        @TargetClass(okhttp3.internal.platform.Jdk9Platform::class)
        @Delete
        class TargetGetAccount

        @TargetClass(okhttp3.internal.platform.Jdk8Platform::class)
        @Delete
        class TargetPostAccount
    ''')
    assert result.module.parse_error is None
    assert [(c.name, c.line) for c in result.module.classes] == [
        ("TargetDeleteAccount", 6),
        ("TargetPutAccount", 10),
        ("TargetGetAccount", 14),
        # The last chain head starts at its second annotation: the quirk
        # splits the final chain after the `::class` argument.
        ("TargetPostAccount", 19),
    ]
    assert result.module.functions == []
    assert result.frameworks == set()
    assert result.module.name == "okhttp3.internal.graal.TargetDeleteAccount"


def test_classes_on_one_line_sort_by_name():
    # Emission is already in source order -- every class is appended in its
    # parent frame's forward loop, a recovered wrapped class included -- so
    # removing the (line, name) sort cannot be caught by sequence tests. Its
    # only observable case is siblings declared on one line, which sort by
    # name (round-4 decision): Zeta is declared first, Alpha sorts first.
    result = _analyze("One.kt", '''
        package p
        class Outer {
            class Zeta; class Alpha
        }
    ''')
    assert [(c.name, c.line) for c in result.module.classes] == [
        ("Outer", 2),
        ("Outer.Alpha", 3),
        ("Outer.Zeta", 3),
    ]


def test_recovered_class_counts_for_module_name_and_type_index():
    # A class recovered from the wrapped expression is a type of this file
    # like any other (item 30): as the first type it names the module, and it
    # shadows a same-named framework type (R5) so `client.get()` is not an
    # HTTP read.
    result = _analyze("Client.kt", '''
        package p
        const val X = 1
        // header comment
        @Controller
        @RequestMapping("/api")
        internal class HttpClient {
            fun get(): Int = 1
        }
        class Client(private val client: HttpClient) {
            fun fetch() = client.get()
        }
    ''')
    assert result.module.name == "p.HttpClient"
    assert "HttpClient" in [c.name for c in result.module.classes]
    assert _effects(result, "Client.fetch") == []
    assert "p.HttpClient.HttpClient.get" in _func(result, "Client.fetch").calls


def test_declared_modifiers_are_not_double_applied():
    result = _analyze("Norm.kt", '''
        package com.shop
        /** Doc. */
        @PreAuthorize("hasRole('ADMIN')")
        @RestController
        @RequestMapping("/admin")
        class Admin {
            @GetMapping("/x")
            fun x() = 1
            @GetMapping("/y")
            fun y() = 2
        }
    ''')
    assert result.frameworks == {"spring"}
    eps = result.entry_points
    assert len(eps) == 2
    assert all(e.middleware == ["spring_security.PreAuthorize"] for e in eps)

    # The same guard with a real detached group: a two-annotation group the
    # grammar parked in an expression sits beside a class that carries an
    # annotation of its own (item 46). Adoption must not fire -- the group's
    # `/stale` prefix must not stack onto the class on top of its own
    # modifiers.
    result = _analyze("Own.kt", '''
        val anchor = 1
        // boundary
        @Controller
        @RequestMapping("/stale")
        @RestController
        class Own(private val x: Int) {
            @GetMapping("/ok")
            fun ok() = 1
        }
    ''')
    assert [(e.method, e.path) for e in result.entry_points] == [("GET", "/ok")]
    assert all(e.middleware == [] for e in result.entry_points)
