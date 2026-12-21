package com.shop.controller

import com.shop.model.Order
import com.shop.model.PaymentRequest
import com.shop.model.Receipt
import com.shop.repository.OrderRepository
import com.shop.service.PaymentService
import com.shop.table.OrderTable
import org.jetbrains.exposed.sql.update
import org.springframework.security.access.prepost.PreAuthorize
import org.springframework.web.bind.annotation.*

@RestController
@RequestMapping("/api/orders")
class OrderController(
    private val orders: OrderRepository,
    private val payments: PaymentService,
) {
    @GetMapping
    fun list(@RequestParam(name = "status", required = false) status: String?): List<Order> = orders.findAll()

    @PostMapping
    @PreAuthorize("hasRole('USER')")
    fun create(@RequestBody order: Order): Order = orders.save(order)

    @PostMapping("/{id}/pay")
    @PreAuthorize("hasRole('USER')")
    fun pay(@PathVariable id: Long, @RequestBody request: PaymentRequest): Receipt = payments.charge(id, request)

    @DeleteMapping("/{id}")
    @PreAuthorize("hasRole('ADMIN')")
    fun cancel(@PathVariable id: Long) {
        orders.deleteById(id)
    }

    @PutMapping("/{id}")
    fun replace(@PathVariable id: Long, @RequestBody order: Order): Order {
        OrderTable.update({ OrderTable.id eq id }) {
            it[status] = order.status
        }
        return order
    }
}
