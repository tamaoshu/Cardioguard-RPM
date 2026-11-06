package ua.ztu.cardioguard.config;

import java.time.Duration;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.client.RestTemplate;

@Configuration
public class HttpClientConfig {

    @Bean
    public RestTemplate restTemplate(RestTemplateBuilder builder, CardioguardProperties properties) {
        int timeoutMs = properties.aiDsp() != null ? properties.aiDsp().timeoutMs() : 60_000;
        return builder
                .setConnectTimeout(Duration.ofMillis(Math.min(timeoutMs, 10_000)))
                .setReadTimeout(Duration.ofMillis(timeoutMs))
                .build();
    }
}
