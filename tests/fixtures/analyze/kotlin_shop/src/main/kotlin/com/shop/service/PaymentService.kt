package com.shop.service

import com.shop.model.PaymentRequest
import com.shop.model.Receipt
import com.stripe.model.Charge
import org.springframework.stereotype.Service
import org.springframework.web.client.RestTemplate

@Service
class PaymentService(private val restTemplate: RestTemplate) {
    fun charge(orderId: Long, request: PaymentRequest): Receipt {
        val response = restTemplate.postForObject("https://payments.example.com/charge", request, Receipt::class.java)
        Charge.create(mapOf("amount" to request.amount, "currency" to request.currency))
        return response ?: Receipt(orderId)
    }
}
