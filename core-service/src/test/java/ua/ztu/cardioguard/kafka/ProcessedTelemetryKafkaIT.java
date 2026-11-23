package ua.ztu.cardioguard.kafka;

import static org.assertj.core.api.Assertions.assertThat;
import static org.awaitility.Awaitility.await;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.time.Duration;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.kafka.core.KafkaTemplate;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;
import ua.ztu.cardioguard.support.TestFixtures;

class ProcessedTelemetryKafkaIT extends AbstractIntegrationTest {

    @Autowired
    private KafkaTemplate<String, String> kafkaTemplate;

    @Autowired
    private ObjectMapper objectMapper;

    @Test
    void processedMessage_persistsCriticalAlertAfterConsecutiveWindows() throws Exception {
        User doctor = persistDoctor("kafka@test.local", "Doctor123!");
        UUID token = UUID.randomUUID();
        PatientProfile patient = persistPatient(doctor, "Kafka Patient", token);

        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.90, false, 0.88, "ARRHYTHMIA");
        String json = objectMapper.writeValueAsString(critical);

        kafkaTemplate.send(KafkaConfig.TOPIC_PROCESSED, token.toString(), json).get();
        kafkaTemplate.send(KafkaConfig.TOPIC_PROCESSED, token.toString(), json).get();

        await().atMost(Duration.ofSeconds(20)).untilAsserted(() ->
                assertThat(clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId()))
                        .hasSize(1)
        );

        var alert = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId()).getFirst();
        assertThat(alert.getDetectedClass()).isEqualTo("ARRHYTHMIA");
        assertThat(alert.getConfidence()).isEqualTo(0.88);
        assertThat(alert.isAcknowledged()).isFalse();
    }

    @Test
    void processedMessage_doesNotLeakPatientNameIntoAlertRow() throws Exception {
        User doctor = persistDoctor("kafka2@test.local", "Doctor123!");
        UUID token = UUID.randomUUID();
        PatientProfile patient = persistPatient(doctor, "Secret Name Should Not Persist Here", token);

        ProcessedMessage critical = TestFixtures.processed(
                token, true, 0.91, false, 0.95, "AFIB");
        String json = objectMapper.writeValueAsString(critical);
        assertThat(json).doesNotContain("Secret Name");

        kafkaTemplate.send(KafkaConfig.TOPIC_PROCESSED, token.toString(), json).get();
        kafkaTemplate.send(KafkaConfig.TOPIC_PROCESSED, token.toString(), json).get();

        await().atMost(Duration.ofSeconds(20)).untilAsserted(() ->
                assertThat(clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId()))
                        .isNotEmpty()
        );

        var alert = clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId()).getFirst();
        assertThat(alert.getDetectedClass()).isEqualTo("AFIB");
        assertThat(alert.getPatient().getId()).isEqualTo(patient.getId());
    }
}
