package ua.ztu.cardioguard.config;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.time.Duration;
import org.junit.jupiter.api.Test;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.support.TestFixtures;

class HttpClientConfigTest {

    @Test
    void restTemplate_usesAiDspTimeout_andNullAiDspFallback() {
        RestTemplateBuilder builder = mock(RestTemplateBuilder.class);
        RestTemplate template = mock(RestTemplate.class);
        when(builder.setConnectTimeout(any(Duration.class))).thenReturn(builder);
        when(builder.setReadTimeout(any(Duration.class))).thenReturn(builder);
        when(builder.build()).thenReturn(template);

        HttpClientConfig config = new HttpClientConfig();
        assertThat(config.restTemplate(builder, TestFixtures.properties())).isSameAs(template);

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
        assertThat(config.restTemplate(builder, noAi)).isSameAs(template);
    }
}
