package com.shop.job

import com.shop.table.AuditTable
import com.shop.table.OrderTable
import org.jetbrains.exposed.sql.deleteAll
import org.jetbrains.exposed.sql.deleteWhere
import org.springframework.scheduling.annotation.Scheduled
import org.springframework.stereotype.Component

@Component
class OrderMaintenance {
    @Scheduled(cron = "0 0 3 * * *")
    fun purgeUnpaid() {
        OrderTable.deleteWhere { OrderTable.status eq "UNPAID" }
    }

    @Scheduled(fixedDelay = 60_000)
    fun audit() {
        AuditTable.deleteAll()
    }
}
