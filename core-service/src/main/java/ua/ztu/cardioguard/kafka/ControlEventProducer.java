package ua.ztu.cardioguard.kafka;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Component;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.dto.TelemetryDtos.ControlRequest;
import ua.ztu.cardioguard.dto.TelemetryDtos.GeneratorParams;

@Component
public class ControlEventProducer {

    private static final Logger log = LoggerFactory.getLogger(ControlEventProducer.class);

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public ControlEventProducer(KafkaTemplate<String, String> kafkaTemplate, ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publish(UUID telemetryToken, ControlRequest request) {
        try {
            ObjectNode root = objectMapper.createObjectNode();
            root.put("telemetry_token", telemetryToken.toString());
            root.put("command", request.command());
            if (request.mode() != null) {
                root.put("mode", request.mode());
            }
            ObjectNode params = root.putObject("params");
            GeneratorParams p = request.params() != null
                    ? request.params()
                    : new GeneratorParams(null, null, null, null, null);
            if (p.bpm() != null) {
                params.put("bpm", p.bpm());
            }
            if (p.rhythmType() != null) {
                params.put("rhythm_type", p.rhythmType());
            }
            if (p.noiseLevel() != null) {
                params.put("noise_level", p.noiseLevel());
            }
            if (p.baselineDrift() != null) {
                params.put("baseline_drift", p.baselineDrift());
            }
            if (p.profile() != null) {
                params.put("profile", p.profile());
            }
            String payload = objectMapper.writeValueAsString(root);
            kafkaTemplate.send(KafkaConfig.TOPIC_CONTROL, telemetryToken.toString(), payload);
            log.info("Published control command={} token={}", request.command(), telemetryToken);
        } catch (Exception ex) {
            throw new IllegalStateException("Failed to publish telemetry.control", ex);
        }
    }
}
