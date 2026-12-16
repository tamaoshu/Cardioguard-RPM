package ua.ztu.cardioguard.config;

import static org.assertj.core.api.Assertions.assertThat;

import com.sun.net.httpserver.HttpServer;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import org.springframework.boot.restclient.RestTemplateBuilder;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.support.TestFixtures;

class HttpClientConfigTest {

    @Test
    void restTemplate_usesHttp11WithoutUpgradeAndHandlesNullAiDspFallback() throws Exception {
        HttpClientConfig config = new HttpClientConfig();
        RestTemplate template = config.restTemplate(new RestTemplateBuilder(), TestFixtures.properties());
        assertThat(template.getRequestFactory()).isInstanceOf(JdkClientHttpRequestFactory.class);

        AtomicReference<String> receivedUpgrade = new AtomicReference<>();
        AtomicReference<String> receivedBody = new AtomicReference<>();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/llm/soap", exchange -> {
            receivedUpgrade.set(exchange.getRequestHeaders().getFirst("Upgrade"));
            receivedBody.set(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] resp = "{\"ok\":true}".getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, resp.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(resp);
            }
        });
        server.start();
        try {
            String url = "http://127.0.0.1:" + server.getAddress().getPort() + "/llm/soap";
            String response = template.postForObject(url, Map.of("session_metrics", Map.of("hr_bpm_mean", 72)), String.class);
            assertThat(response).contains("ok");
            assertThat(receivedUpgrade.get()).isNull();
            assertThat(receivedBody.get()).contains("session_metrics");
        } finally {
            server.stop(0);
        }

        CardioguardProperties base = TestFixtures.properties();
        CardioguardProperties noAi = new CardioguardProperties(
                base.piiEncryptionKey(),
                base.jwt(),
                base.cors(),
                base.alert(),
                base.seed(),
                null,
                base.influx(),
                base.soap()
        );
        RestTemplate fallbackTemplate = config.restTemplate(new RestTemplateBuilder(), noAi);
        assertThat(fallbackTemplate.getRequestFactory()).isInstanceOf(JdkClientHttpRequestFactory.class);
    }
}
