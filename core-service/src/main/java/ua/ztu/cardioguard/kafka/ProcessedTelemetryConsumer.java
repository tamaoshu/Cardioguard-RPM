package ua.ztu.cardioguard.kafka;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.stereotype.Component;
import ua.ztu.cardioguard.config.KafkaConfig;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.service.AlertService;
import ua.ztu.cardioguard.websocket.TelemetryWsService;

@Component
public class ProcessedTelemetryConsumer {

    private static final Logger log = LoggerFactory.getLogger(ProcessedTelemetryConsumer.class);

    private final ObjectMapper objectMapper;
    private final TelemetryWsService telemetryWsService;
    private final AlertService alertService;

    public ProcessedTelemetryConsumer(
            ObjectMapper objectMapper,
            TelemetryWsService telemetryWsService,
            AlertService alertService
    ) {
        this.objectMapper = objectMapper;
        this.telemetryWsService = telemetryWsService;
        this.alertService = alertService;
    }

    @KafkaListener(topics = KafkaConfig.TOPIC_PROCESSED, groupId = "core-service")
    public void onMessage(String payload) {
        try {
            ProcessedMessage message = objectMapper.readValue(payload, ProcessedMessage.class);
            telemetryWsService.publishProcessed(message);
            alertService.evaluateProcessed(message);
        } catch (Exception ex) {
            log.warn("Failed to process telemetry.processed payload: {}", ex.toString());
        }
    }
}
