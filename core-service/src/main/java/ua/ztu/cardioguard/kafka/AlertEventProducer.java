package ua.ztu.cardioguard.kafka;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Component;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.domain.ClinicalAlert;

@Component
public class AlertEventProducer {

    private static final Logger log = LoggerFactory.getLogger(AlertEventProducer.class);

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public AlertEventProducer(KafkaTemplate<String, String> kafkaTemplate, ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publish(ClinicalAlert alert, UUID telemetryToken) {
        try {
            ObjectNode root = objectMapper.createObjectNode();
            root.put("telemetry_token", telemetryToken.toString());
            root.put("alert_id", alert.getId().toString());
            root.put("detected_class", alert.getDetectedClass());
            root.put("confidence", alert.getConfidence());
            root.put("hr_bpm", alert.getHrBpm());
            root.put("sdnn_ms", alert.getSdnnMs());
            root.put("rmssd_ms", alert.getRmssdMs());
            root.put("sqi_score", alert.getSqiScore());
            String payload = objectMapper.writeValueAsString(root);
            kafkaTemplate.send(KafkaConfig.TOPIC_ALERTS, telemetryToken.toString(), payload);
            log.info("Published telemetry.alerts for token={}", telemetryToken);
        } catch (Exception ex) {
            log.warn("Failed to publish telemetry.alerts: {}", ex.toString());
        }
    }
}
