package com.shop.table

import org.jetbrains.exposed.dao.id.IntIdTable
import org.jetbrains.exposed.sql.Table

object OrderTable : IntIdTable("orders") {
    val status = varchar("status", 32)
}

object AuditTable : Table("audit_log") {
    val event = varchar("event", 255)
}
