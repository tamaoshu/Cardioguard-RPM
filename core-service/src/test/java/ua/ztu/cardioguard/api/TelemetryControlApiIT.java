package ua.ztu.cardioguard.api;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.time.Duration;
import java.util.Collections;
import java.util.Map;
import java.util.UUID;
import org.apache.kafka.clients.consumer.ConsumerConfig;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.apache.kafka.clients.consumer.KafkaConsumer;
import org.apache.kafka.common.serialization.StringDeserializer;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.kafka.test.EmbeddedKafkaBroker;
import org.springframework.kafka.test.utils.KafkaTestUtils;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class TelemetryControlApiIT extends AbstractIntegrationTest {

    @Autowired
    private EmbeddedKafkaBroker embeddedKafka;

    @Test
    void control_publishesDeidentifiedCommand() throws Exception {
        User doctor = persistDoctor("control@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Control Patient", UUID.randomUUID());

        Map<String, Object> consumerProps = KafkaTestUtils.consumerProps(
                "control-it", "true", embeddedKafka);
        consumerProps.put(ConsumerConfig.AUTO_OFFSET_RESET_CONFIG, "earliest");
        try (KafkaConsumer<String, String> consumer = new KafkaConsumer<>(
                consumerProps, new StringDeserializer(), new StringDeserializer())) {
            consumer.subscribe(Collections.singletonList(KafkaConfig.TOPIC_CONTROL));

            mockMvc.perform(post("/api/telemetry/" + patient.getId() + "/control")
                            .header("Authorization", bearer(doctor))
                            .contentType(MediaType.APPLICATION_JSON)
                            .content("""
                                    {
                                      "command":"start",
                                      "mode":"synthetic",
                                      "params":{"bpm":72.0,"rhythm_type":"NSR","noise_level":0.05}
                                    }
                                    """))
                    .andExpect(status().isOk())
                    .andExpect(jsonPath("$.accepted").value(true))
                    .andExpect(jsonPath("$.telemetryToken")
                            .value(patient.getTelemetryToken().toString()));

            ConsumerRecord<String, String> record = KafkaTestUtils.getSingleRecord(
                    consumer, KafkaConfig.TOPIC_CONTROL, Duration.ofSeconds(10));

            assertThat(record.key()).isEqualTo(patient.getTelemetryToken().toString());
            assertThat(record.value()).contains("\"command\":\"start\"");
            assertThat(record.value()).contains(patient.getTelemetryToken().toString());
            assertThat(record.value()).doesNotContain("Control Patient");
            assertThat(record.value()).doesNotContain(doctor.getEmail());
        }
    }

    @Test
    void control_missingCommand_validationError() throws Exception {
        User doctor = persistDoctor("control2@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(doctor, "Control Patient 2", UUID.randomUUID());

        mockMvc.perform(post("/api/telemetry/" + patient.getId() + "/control")
                        .header("Authorization", bearer(doctor))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"mode":"synthetic"}
                                """))
                .andExpect(status().isBadRequest());
    }

    @Test
    void control_foreignDoctor_forbidden() throws Exception {
        User owner = persistDoctor("cowner@test.local", "Doctor123!");
        User other = persistDoctor("cother@test.local", "Doctor123!");
        PatientProfile patient = persistPatient(owner, "Owned", UUID.randomUUID());

        mockMvc.perform(post("/api/telemetry/" + patient.getId() + "/control")
                        .header("Authorization", bearer(other))
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"command":"stop"}
                                """))
                .andExpect(status().isForbidden());
    }
}
