package com.shop.model

data class Order(val id: Long, val status: String)

data class PaymentRequest(
    val amount: Int,
    val currency: String,
)

data class Receipt(
    val orderId: Long,
)
