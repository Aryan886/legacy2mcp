component output="false" {
    property name="datasource";

    public void function sendSummary(required string to, required string body) {
        cfmail(to=arguments.to, from="reports@example.com", subject="Registration summary") {
            writeOutput(arguments.body);
        }
        fileWrite("/var/log/reports.log", arguments.to);
    }

    remote struct function health() {
        return { "ok": true };
    }
}
