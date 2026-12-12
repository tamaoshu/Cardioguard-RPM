package ua.ztu.cardioguard.kafka;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.kafka.core.KafkaTemplate;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.dto.TelemetryDtos.ControlRequest;
import ua.ztu.cardioguard.dto.TelemetryDtos.GeneratorParams;

class ControlEventProducerTest {

    private KafkaTemplate<String, String> kafkaTemplate;
    private ControlEventProducer producer;
    private final ObjectMapper objectMapper = new ObjectMapper();

    @BeforeEach
    @SuppressWarnings("unchecked")
    void setUp() {
        kafkaTemplate = mock(KafkaTemplate.class);
        producer = new ControlEventProducer(kafkaTemplate, objectMapper);
    }

    @Test
    void publish_sendsDeidentifiedJsonWithTokenAsKey() throws Exception {
        UUID token = UUID.randomUUID();
        ControlRequest request = new ControlRequest(
                "start",
                "synthetic",
                new GeneratorParams(75.0, "NSR", 0.1, true, "rest")
        );

        producer.publish(token, request);

        ArgumentCaptor<String> payloadCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(
                eq(KafkaConfig.TOPIC_CONTROL),
                eq(token.toString()),
                payloadCaptor.capture()
        );

        JsonNode root = objectMapper.readTree(payloadCaptor.getValue());
        assertThat(root.get("telemetry_token").asText()).isEqualTo(token.toString());
        assertThat(root.get("command").asText()).isEqualTo("start");
        assertThat(root.get("mode").asText()).isEqualTo("synthetic");
        assertThat(root.get("params").get("bpm").asDouble()).isEqualTo(75.0);
        assertThat(root.get("params").get("rhythm_type").asText()).isEqualTo("NSR");
        assertThat(payloadCaptor.getValue()).doesNotContain("full_name");
        assertThat(payloadCaptor.getValue()).doesNotContain("email");
        assertThat(payloadCaptor.getValue()).doesNotContain("patient");
    }

    @Test
    void publish_nullModeAndNullParams_emitsEmptyParamsObject() throws Exception {
        UUID token = UUID.randomUUID();
        ControlRequest request = new ControlRequest("stop", null, null);

        producer.publish(token, request);

        ArgumentCaptor<String> payloadCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(
                eq(KafkaConfig.TOPIC_CONTROL),
                eq(token.toString()),
                payloadCaptor.capture()
        );
        JsonNode root = objectMapper.readTree(payloadCaptor.getValue());
        assertThat(root.has("mode")).isFalse();
        assertThat(root.get("params").isObject()).isTrue();
        assertThat(root.get("params").size()).isZero();
    }

    @Test
    void publish_kafkaFailure_wrapsIllegalState() {
        UUID token = UUID.randomUUID();
        when(kafkaTemplate.send(eq(KafkaConfig.TOPIC_CONTROL), eq(token.toString()), anyString()))
                .thenThrow(new RuntimeException("broker down"));

        assertThatThrownBy(() ->
                        producer.publish(token, new ControlRequest("start", "synthetic", null)))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("Failed to publish");
    }
}
