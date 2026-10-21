package ua.ztu.cardioguard.websocket;

import java.util.UUID;
import org.springframework.messaging.simp.SimpMessagingTemplate;
import org.springframework.stereotype.Service;
import ua.ztu.cardioguard.dto.AlertDtos.AlertResponse;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.dto.TelemetryDtos.RiskStatusPayload;

@Service
public class TelemetryWsService {

    private final SimpMessagingTemplate messagingTemplate;

    public TelemetryWsService(SimpMessagingTemplate messagingTemplate) {
        this.messagingTemplate = messagingTemplate;
    }

    public void publishProcessed(ProcessedMessage message) {
        messagingTemplate.convertAndSend(telemetryDestination(message.telemetryToken()), message);
    }

    public void publishRisk(RiskStatusPayload payload) {
        messagingTemplate.convertAndSend(riskDestination(payload.telemetryToken()), payload);
    }

    public void publishAlert(AlertResponse alert, UUID telemetryToken) {
        messagingTemplate.convertAndSend(alertsDestination(telemetryToken), alert);
    }

    public static String telemetryDestination(UUID token) {
        return "/topic/telemetry." + token;
    }

    public static String riskDestination(UUID token) {
        return "/topic/risk." + token;
    }

    public static String alertsDestination(UUID token) {
        return "/topic/alerts." + token;
    }
}
