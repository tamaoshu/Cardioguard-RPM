package ua.ztu.cardioguard.kafka;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.kafka.core.KafkaTemplate;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.TestFixtures;

class AlertEventProducerTest {

    private KafkaTemplate<String, String> kafkaTemplate;
    private AlertEventProducer producer;
    private final ObjectMapper objectMapper = new ObjectMapper();

    @BeforeEach
    @SuppressWarnings("unchecked")
    void setUp() {
        kafkaTemplate = mock(KafkaTemplate.class);
        producer = new AlertEventProducer(kafkaTemplate, objectMapper);
    }

    @Test
    void publish_payloadContainsTokenNotPatientName() throws Exception {
        User doctor = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        var patient = TestFixtures.patient(UUID.randomUUID(), doctor, UUID.randomUUID(), 0.7);
        ClinicalAlert alert = TestFixtures.alert(UUID.randomUUID(), patient);
        UUID token = patient.getTelemetryToken();

        producer.publish(alert, token);

        ArgumentCaptor<String> payloadCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(
                eq(KafkaConfig.TOPIC_ALERTS),
                eq(token.toString()),
                payloadCaptor.capture()
        );

        JsonNode root = objectMapper.readTree(payloadCaptor.getValue());
        assertThat(root.get("telemetry_token").asText()).isEqualTo(token.toString());
        assertThat(root.get("alert_id").asText()).isEqualTo(alert.getId().toString());
        assertThat(root.get("detected_class").asText()).isEqualTo("ARRHYTHMIA");
        assertThat(payloadCaptor.getValue()).doesNotContain("full_name");
        assertThat(payloadCaptor.getValue()).doesNotContain("Demo");
        assertThat(payloadCaptor.getValue()).doesNotContain(doctor.getEmail());
    }
}
