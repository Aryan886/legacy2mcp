from pathlib import Path

from legacy2mcp.analysis.analyzers import cfml
from legacy2mcp.analysis.pipeline import run_analysis
from legacy2mcp.analysis.risk import rules
from legacy2mcp.analysis.walk import LANGUAGE_BY_EXT, SourceFile

FIXTURES = Path(__file__).parent / "fixtures" / "analyze"


def analyze(tmp_path: Path, rel: str, text: str):
    source = SourceFile(path=tmp_path / Path(rel).name, rel=rel, language="cfml")
    return cfml.CFMLAnalyzer().analyze(source, text)


def routes(tmp_path: Path, rel: str, text: str):
    return {(e.method, e.path): e.handler for e in analyze(tmp_path, rel, text).entry_points}


def effects(tmp_path: Path, rel: str, text: str, qualname: str | None = None):
    result = analyze(tmp_path, rel, text)
    found = [f for f in result.module.functions if qualname is None or f.qualname == qualname]
    return [(e.kind, e.op, e.detail, e.verb, e.line) for f in found for e in f.side_effects]


def test_cfml_extensions_are_walked():
    assert LANGUAGE_BY_EXT[".cfm"] == LANGUAGE_BY_EXT[".cfc"] == "cfml"


def test_pages_become_routes_at_their_own_path(tmp_path: Path):
    assert routes(tmp_path, "index.cfm", "<p>hi</p>") == {("ANY", "/"): "index.cfm::index"}
    assert routes(tmp_path, "orders/index.cfm", "<p>hi</p>") == {("ANY", "/orders/"): "orders/index.cfm::orders/index"}
    assert routes(tmp_path, "orders/list.cfm", "<p>hi</p>") == {
        ("ANY", "/orders/list.cfm"): "orders/list.cfm::orders/list"
    }


def test_the_request_prelude_is_not_a_url(tmp_path: Path):
    assert routes(tmp_path, "Application.cfm", "<cfparam name='url.x' default='1'>") == {}
    # Application.cfc is a component: no route, but its functions are read.
    result = analyze(tmp_path, "Application.cfc", "<cfcomponent><cffunction name='onRequestStart'></cffunction></cfcomponent>")
    assert result.entry_points == []
    assert [f.qualname for f in result.module.functions] == ["Application.onRequestStart"]


def test_remote_component_methods_are_routes(tmp_path: Path):
    found = routes(
        tmp_path,
        "api/Orders.cfc",
        """<cfcomponent>
  <cffunction name="list" access="remote" returntype="array"></cffunction>
  <cffunction name="save" access="public"></cffunction>
  <cffunction name="drop" access="remote"></cffunction>
</cfcomponent>
""",
    )
    assert found == {
        ("ANY", "/api/Orders.cfc?method=list"): "api/Orders.cfc::Orders.list",
        ("ANY", "/api/Orders.cfc?method=drop"): "api/Orders.cfc::Orders.drop",
    }


def test_coldbox_handler_actions(tmp_path: Path):
    found = routes(
        tmp_path,
        "handlers/admin/Users.cfc",
        """<cfcomponent extends="coldbox.system.EventHandler">
  <cffunction name="index" access="public"></cffunction>
  <cffunction name="show" access="public"></cffunction>
  <cffunction name="onMissingAction" access="public"></cffunction>
  <cffunction name="helper" access="private"></cffunction>
</cfcomponent>
""",
    )
    assert found == {
        ("ANY", "/admin/Users"): "handlers/admin/Users.cfc::Users.index",
        ("ANY", "/admin/Users/show"): "handlers/admin/Users.cfc::Users.show",
    }


def test_a_component_that_does_not_extend_EventHandler_is_not_a_handler(tmp_path: Path):
    found = routes(
        tmp_path,
        "handlers/Thing.cfc",
        '<cfcomponent extends="model.Base"><cffunction name="index" access="public"></cffunction></cfcomponent>',
    )
    assert found == {}


def test_fw1_controller_actions(tmp_path: Path):
    found = routes(
        tmp_path,
        "controllers/registrations.cfc",
        """<cfcomponent>
  <cffunction name="before" access="public"><cfargument name="rc" type="struct"></cffunction>
  <cffunction name="create" access="public">
    <cfargument name="rc" type="struct">
    <cfset rc.id = 1>
  </cffunction>
  <cffunction name="helper" access="public"><cfargument name="x" type="string"></cffunction>
  <cffunction name="secret" access="private"><cfargument name="rc" type="struct"></cffunction>
</cfcomponent>
""",
    )
    assert found == {
        ("ANY", "/index.cfm?action=registrations.create"): "controllers/registrations.cfc::registrations.create"
    }


def test_side_effects_cover_the_documented_kinds(tmp_path: Path):
    assert effects(
        tmp_path,
        "p.cfm",
        """<cfquery name="a" datasource="d">INSERT INTO orders (id) VALUES (1)</cfquery>
<cfquery name="b" datasource="d">SELECT * FROM orders</cfquery>
<cfstoredproc procedure="dbo.Archive" datasource="d"></cfstoredproc>
<cfhttp url="https://api.example.com/charge" method="post"></cfhttp>
<cfhttp url="https://api.example.com/rates"></cfhttp>
<cfmail to="a@example.com" from="b@example.com" subject="x">hi</cfmail>
<cffile action="write" file="/tmp/out.csv">
<cffile action="read" file="/tmp/in.csv">
<cflogin>
  <cflocation url="/login.cfm">
</cflogin>
""",
    ) == [
        ("db", "write", "orders", "INSERT", 1),
        ("db", "read", "orders", "SELECT", 2),
        ("db", "unknown", "dbo.Archive", "stored procedure", 3),
        ("http_out", "write", "https://api.example.com/charge", "post", 4),
        ("http_out", "read", "https://api.example.com/rates", "get", 5),
        ("email", "write", "", "send", 6),
        ("file", "write", "/tmp/out.csv", "write", 7),
        ("file", "read", "/tmp/in.csv", "read", 8),
        ("auth", "read", "", "cflogin", 9),
    ]


def test_script_calls_are_side_effects(tmp_path: Path):
    assert effects(
        tmp_path,
        "lib/Mailer.cfc",
        """component {
    public void function send(required string to) {
        cfmail(to=arguments.to, from="x@example.com", subject="hi") {
            writeOutput("body");
        }
        queryExecute("DELETE FROM mail_log WHERE address = ?", [arguments.to]);
    }
}
""",
    ) == [
        ("email", "write", "", "send", 3),
        ("db", "write", "mail_log", "DELETE", 6),
    ]


def test_a_query_of_queries_is_not_a_database_read(tmp_path: Path):
    assert effects(
        tmp_path,
        "p.cfm",
        '<cfquery name="mem" dbtype="query">SELECT * FROM q1</cfquery>',
    ) == []


def test_sql_that_cannot_be_classified_is_never_read_only(tmp_path: Path):
    assert effects(tmp_path, "p.cfm", '<cfquery name="x" datasource="d">#variables.sql#</cfquery>') == [
        ("db", "unknown", "", "dynamic sql", 1)
    ]
    assert effects(tmp_path, "p.cfm", '<cfset r = queryExecute(variables.sql)>') == [
        ("db", "unknown", "", "queryExecute", 1)
    ]


def test_a_stored_procedure_is_a_write_to_review_not_a_read():
    from legacy2mcp.analysis.model import SideEffect

    effect = SideEffect(kind="db", op="unknown", call="cfstoredproc", line=4,
                        detail="dbo.Archive", verb="stored procedure")
    level, reason = rules.classify_effect(effect, "dbo.Archive")
    assert level == rules.LOW
    assert "dbo.Archive" in reason and "not visible" in reason


def test_inputs_and_where_a_caller_supplies_them(tmp_path: Path):
    found = analyze(
        tmp_path,
        "register.cfm",
        """<cfparam name="form.email" default="">
<cfset id = url.id>
<cfset echo = form.email>
<cfset name = rc.name>
<cfset rc.written = 1>
""",
    )
    params = {p.name: p.location for p in found.entry_points[0].params}
    assert params == {"email": "form", "id": "query", "name": None}
    assert "written" not in params  # a scope write is not an input


def test_arguments_and_framework_inputs(tmp_path: Path):
    arguments = analyze(
        tmp_path,
        "api/Orders.cfc",
        """<cfcomponent>
  <cffunction name="show" access="remote">
    <cfargument name="orderId" type="numeric" required="true">
    <cfargument name="verbose" type="boolean" required="false">
  </cffunction>
</cfcomponent>
""",
    ).entry_points[0]
    assert [(p.name, p.type, p.required, p.location) for p in arguments.params] == [
        ("orderId", "numeric", True, None),
        ("verbose", "boolean", False, None),
    ]

    coldbox = analyze(
        tmp_path,
        "handlers/Orders.cfc",
        """<cfcomponent extends="coldbox.system.EventHandler">
  <cffunction name="show" access="public">
    <cfargument name="event" type="any">
    <cfset var id = event.getValue("id")>
  </cffunction>
</cfcomponent>
""",
    ).entry_points[0]
    assert {p.name: p.location for p in coldbox.params} == {"event": None, "id": None}


def test_an_included_page_is_followed_and_its_write_is_not_dropped(tmp_path: Path):
    root = tmp_path / "site"
    (root / "admin").mkdir(parents=True)
    (root / "includes").mkdir(parents=True)
    (root / "admin" / "report.cfm").write_text('<cfinclude template="../includes/_audit.cfm">\n')
    (root / "includes" / "_audit.cfm").write_text(
        '<cfquery datasource="d">\n  INSERT INTO audit_log (actor) VALUES (1)\n</cfquery>\n'
    )
    analysis = run_analysis(root)
    flow = next(f for f in analysis.flows if f.entry_name == "ANY /admin/report.cfm")
    assert flow.risk == "low_risk_write"
    assert any(step.kind == "call" and step.function.endswith("includes/_audit") for step in flow.steps)
    assert any(reason.where == "includes/_audit.cfm:1" for reason in flow.reasons)


def test_a_write_behind_a_service_object_is_not_read_only(tmp_path: Path):
    root = tmp_path / "site"
    (root / "model").mkdir(parents=True)
    (root / "model" / "RegistrationService.cfc").write_text(
        """<cfcomponent>
  <cffunction name="register" access="public">
    <cfargument name="email" type="string" required="true">
    <cfquery datasource="d">INSERT INTO registrations (email) VALUES ('#arguments.email#')</cfquery>
  </cffunction>
</cfcomponent>
"""
    )
    (root / "register.cfm").write_text(
        """<cfset svc = createObject("component", "model.RegistrationService")>
<cfset svc.register(form.email)>
"""
    )
    analysis = run_analysis(root)
    flow = next(f for f in analysis.flows if f.entry_name == "ANY /register.cfm")
    assert flow.risk == "low_risk_write"
    assert flow.authenticated is False
    assert any(step.kind == "call" and step.function.endswith("RegistrationService.register") for step in flow.steps)


def test_a_method_chained_off_getInstance_is_followed(tmp_path: Path):
    root = tmp_path / "site"
    (root / "model").mkdir(parents=True)
    (root / "handlers").mkdir(parents=True)
    (root / "model" / "RegistrationService.cfc").write_text(
        """<cfcomponent>
  <cffunction name="cancel" access="public">
    <cfargument name="id" type="numeric" required="true">
    <cfquery datasource="d">DELETE FROM registrations WHERE id = #arguments.id#</cfquery>
  </cffunction>
</cfcomponent>
"""
    )
    (root / "handlers" / "Registrations.cfc").write_text(
        """<cfcomponent extends="coldbox.system.EventHandler">
  <cffunction name="cancel" access="public">
    <cfargument name="event" type="any">
    <cfset getInstance("model.RegistrationService").cancel(event.getValue("id"))>
  </cffunction>
</cfcomponent>
"""
    )
    analysis = run_analysis(root)
    flow = next(f for f in analysis.flows if f.entry_name == "ANY /Registrations/cancel")
    assert flow.risk == "high_risk"
    assert any("deletes registrations" in reason.text for reason in flow.reasons)


def test_a_script_component_is_read(tmp_path: Path):
    result = analyze(
        tmp_path,
        "lib/ReportMailer.cfc",
        """component output="false" {
    property name="datasource";

    public void function sendSummary(required string to, required string body) {
        cfmail(to=arguments.to, from="r@example.com", subject="Summary") {
            writeOutput(arguments.body);
        }
        fileWrite("/var/log/reports.log", arguments.to);
    }

    remote struct function health() {
        return { "ok": true };
    }
}
""",
    )
    # The component body itself declares a property and two functions, so it
    # has no code of its own and is not kept as a function.
    assert [(f.qualname, f.line) for f in result.module.functions] == [
        ("ReportMailer.sendSummary", 4),
        ("ReportMailer.health", 11),
    ]
    assert [(s.kind, s.op) for s in result.module.functions[0].side_effects] == [("email", "write"), ("file", "write")]
    assert [(p.name, p.type, p.required) for p in result.module.functions[0].params] == [
        ("to", "string", True),
        ("body", "string", True),
    ]
    assert {(e.method, e.path) for e in result.entry_points} == {("ANY", "/lib/ReportMailer.cfc?method=health")}


def test_a_byte_order_mark_does_not_hide_a_script_component(tmp_path: Path):
    # ColdBox's own JDBCStore.cfc starts with one; left in place it would stop
    # the file being read as a script component and its queries would vanish.
    result = analyze(
        tmp_path,
        "lib/Store.cfc",
        "\ufeffcomponent {\n"
        '    public void function purge() {\n'
        '        queryExecute("DELETE FROM cache");\n'
        "    }\n"
        "}\n",
    )
    assert result.module.parse_error is None
    assert [(s.kind, s.op, s.detail) for s in result.module.functions[0].side_effects] == [
        ("db", "write", "cache")
    ]


def test_a_script_block_inside_a_page(tmp_path: Path):
    assert effects(
        tmp_path,
        "p.cfm",
        """<cfscript>
  function purge(id) {
    queryExecute("DELETE FROM sessions WHERE id = ?", [arguments.id]);
  }
  purge(url.id);
</cfscript>
""",
    ) == [("db", "write", "sessions", "DELETE", 3)]


def test_a_login_guard_is_authentication_and_a_branch_is_not(tmp_path: Path):
    guarded = analyze(
        tmp_path,
        "admin/refund.cfm",
        """<cflogin>
  <cfif NOT isUserLoggedIn()>
    <cflocation url="/login.cfm">
  </cfif>
</cflogin>
<cfquery datasource="d">DELETE FROM registrations WHERE id = #url.id#</cfquery>
""",
    )
    assert guarded.entry_points[0].middleware == ["cflogin"]

    # A <cflogin> block that only renders something is not a gate, and a page
    # that merely asks who is logged in must not be reported as authenticated.
    branch = analyze(
        tmp_path,
        "help.cfm",
        """<cflogin>
  <p>Please sign in.</p>
</cflogin>
<cfif isUserLoggedIn()><p>Welcome back</p></cfif>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert branch.entry_points[0].middleware == []


def test_getauthuser_inside_a_logged_in_branch_is_not_a_gate(tmp_path: Path):
    # The most common way this is written: show the name only when the caller is
    # already logged in. Anyone can fetch this page, so it is not authenticated.
    branch = analyze(
        tmp_path,
        "hello.cfm",
        """<cfif isUserLoggedIn()>
  <cfset who = getAuthUser() />
  <cfoutput>Hello #who#</cfoutput>
</cfif>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert branch.entry_points[0].middleware == []

    # The same call outside such a branch is a gate: it throws for a caller who
    # is not logged in.
    gate = analyze(
        tmp_path,
        "who.cfm",
        """<cfset who = getAuthUser() />
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert gate.entry_points[0].middleware == ["cflogin"]

    # An else branch is the other side of the same question, and a second
    # condition inside the block can open a gate again.
    other = analyze(
        tmp_path,
        "either.cfm",
        """<cfif isUserLoggedIn()>
  <cfset who = getAuthUser() />
<cfelse>
  <cfset who = getAuthUser() />
</cfif>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert other.entry_points[0].middleware == ["cflogin"]


def test_getauthuser_inside_a_script_login_branch_is_not_a_gate(tmp_path: Path):
    branch = analyze(
        tmp_path,
        "hello.cfm",
        """<cfscript>
  if ( isUserLoggedIn() ) {
    who = getAuthUser();
  }
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert branch.entry_points[0].middleware == []

    gate = analyze(
        tmp_path,
        "who.cfm",
        """<cfscript>
  who = getAuthUser();
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert gate.entry_points[0].middleware == ["cflogin"]


def test_a_braceless_script_login_branch_is_not_a_gate(tmp_path: Path):
    # CFScript allows a single statement with no braces; that body is the
    # logged-in side of the question too, so it proves nothing about the page.
    same_line = analyze(
        tmp_path,
        "hello.cfm",
        """<cfscript>
  if (isUserLoggedIn()) who = getAuthUser();
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert same_line.entry_points[0].middleware == []

    next_line = analyze(
        tmp_path,
        "hello2.cfm",
        """<cfscript>
  if (isUserLoggedIn())
      who = getAuthUser();
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert next_line.entry_points[0].middleware == []

    # A comment line between the `if` and its body is not the body.
    commented = analyze(
        tmp_path,
        "hello4.cfm",
        """<cfscript>
  if (isUserLoggedIn())
  // greet
  who = getAuthUser();
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert commented.entry_points[0].middleware == []

    # A real gate after the masked statement still counts.
    followed = analyze(
        tmp_path,
        "hello3.cfm",
        """<cfscript>
  if (isUserLoggedIn()) who = getAuthUser();
  admin = getAuthUser();
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert followed.entry_points[0].middleware == ["cflogin"]


def test_a_gate_written_in_a_script_condition_still_counts(tmp_path: Path):
    # getAuthUser() throws when nobody is logged in, so asking about it in the
    # condition gates the page even though the branch body is not the gate.
    first = analyze(
        tmp_path,
        "who.cfm",
        """<cfscript>
  if (getAuthUser() != "") {
    x = 1;
  }
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert first.entry_points[0].middleware == ["cflogin"]

    second = analyze(
        tmp_path,
        "admin.cfm",
        """<cfscript>
  if (isUserLoggedIn() && getAuthUser() == "admin") {
    a = 1;
  }
</cfscript>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert second.entry_points[0].middleware == ["cflogin"]

    # The tag form of the same thing, for the same reason.
    tag = analyze(
        tmp_path,
        "who_tag.cfm",
        """<cfif getAuthUser() NEQ "">
  <cfset x = 1>
</cfif>
<cfquery datasource="d">DELETE FROM notes WHERE id = #url.id#</cfquery>
""",
    )
    assert tag.entry_points[0].middleware == ["cflogin"]


def test_an_unclosed_cflogin_does_not_authenticate_the_next_function(tmp_path: Path):
    # A file this broken is not CFML that runs, but the safe answer is still
    # "not authenticated": a guard left open must not leak into the next unit.
    result = analyze(
        tmp_path,
        "api/Orders.cfc",
        """<cfcomponent>
  <cffunction name="broken" access="remote">
    <cflogin>
  </cffunction>
  <cffunction name="save" access="remote">
    <cfquery datasource="d">DELETE FROM orders</cfquery>
  </cffunction>
</cfcomponent>
""",
    )
    middleware = {e.path: e.middleware for e in result.entry_points}
    assert middleware["/api/Orders.cfc?method=save"] == []


def test_parse_failure_is_recorded_not_fatal(tmp_path: Path):
    broken = analyze(tmp_path, "p.cfm", "<cfscript>\n  function ok() {\n    return 1;\n  }\n")
    assert broken.module.parse_error is not None
    assert broken.module.language == "cfml"

    # A tag the scanner cannot read does not hide what follows it.
    recovered = analyze(
        tmp_path,
        "q.cfm",
        '<cfquery datasource="d" name="x>SELECT 1</cfquery>\n<cfquery datasource="d">DELETE FROM orders</cfquery>\n',
    )
    assert recovered.module.parse_error is not None
    assert [(s.kind, s.op, s.detail) for s in recovered.module.functions[0].side_effects] == [
        ("db", "write", "orders")
    ]


def test_commented_out_tags_are_ignored(tmp_path: Path):
    assert effects(
        tmp_path,
        "p.cfm",
        """<!--- <cfquery datasource="d">DELETE FROM orders</cfquery> --->
<cfquery datasource="d">SELECT * FROM orders</cfquery>
""",
    ) == [("db", "read", "orders", "SELECT", 2)]


def test_component_level_code_is_kept_as_a_function(tmp_path: Path):
    result = analyze(
        tmp_path,
        "model/Bootstrap.cfc",
        """<cfcomponent>
  <cfset variables.ready = queryExecute("UPDATE settings SET value = 1")>
  <cffunction name="read" access="public">
    <cfquery datasource="d">SELECT * FROM settings</cfquery>
  </cffunction>
</cfcomponent>
""",
    )
    assert [f.qualname for f in result.module.functions] == ["Bootstrap", "Bootstrap.read"]
    assert [(s.kind, s.op, s.detail) for s in result.module.functions[0].side_effects] == [("db", "write", "settings")]


def test_nothing_in_the_scanned_repo_is_executed(tmp_path: Path):
    # A tag that would run a program, and a component that would be created:
    # both are read as text, and the run still produces an entry point.
    result = analyze(
        tmp_path,
        "p.cfm",
        """<cfexecute name="/bin/rm" arguments="-rf /" timeout="5">
<cfobject component="model.RegistrationService" name="svc">
<cfset svc.register(form.email)>
""",
    )
    assert result.module.parse_error is None
    assert [e.path for e in result.entry_points] == ["/p.cfm"]
    assert "model.RegistrationService.register" in result.module.functions[0].calls


def test_fixture_high_risk_flow_points_at_real_lines():
    analysis = run_analysis(FIXTURES / "cf_registrations")
    flow = next(f for f in analysis.flows if f.entry_name == "ANY /admin/refund.cfm")
    assert flow.risk == "high_risk"
    assert flow.authenticated is True
    reasons = {r.text for r in flow.reasons}
    assert "sends data to an external service (api.stripe.com)" in reasons
    assert "sends email outside the system" in reasons
    root = FIXTURES / "cf_registrations"
    for reason in flow.reasons:
        assert reason.where, f"a reason must point at a line: {reason.text}"
        path, _, line = reason.where.rpartition(":")
        source = root / path
        assert source.is_file(), reason.where
        assert 1 <= int(line) <= len(source.read_text().splitlines()), reason.where


def test_fixture_summary_matches_the_fixture():
    analysis = run_analysis(FIXTURES / "cf_registrations")
    assert analysis.summary.languages["cfml"].files == 14
    assert analysis.summary.frameworks == ["cfml", "coldbox", "fw1"]
    assert analysis.summary.risk["high_risk"] == 2  # the admin refund and the handler that deletes
    # The unauthenticated write the issue asks for, and the one include-guarded
    # page whose guard lives in another file.
    flows = {f.entry_name: f for f in analysis.flows}
    assert flows["ANY /register.cfm"].risk == "low_risk_write"
    assert flows["ANY /register.cfm"].authenticated is False
    assert flows["ANY /admin/reports.cfm"].authenticated is False
    assert flows["ANY /index.cfm?action=registrations.create"].risk == "low_risk_write"
