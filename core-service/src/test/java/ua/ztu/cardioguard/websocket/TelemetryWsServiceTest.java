package ua.ztu.cardioguard.websocket;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;

import java.time.OffsetDateTime;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.messaging.simp.SimpMessagingTemplate;
import ua.ztu.cardioguard.dto.AlertDtos.AlertResponse;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.dto.TelemetryDtos.RiskStatusPayload;
import ua.ztu.cardioguard.support.TestFixtures;

class TelemetryWsServiceTest {

    private SimpMessagingTemplate messagingTemplate;
    private TelemetryWsService service;
    private UUID token;

    @BeforeEach
    void setUp() {
        messagingTemplate = mock(SimpMessagingTemplate.class);
        service = new TelemetryWsService(messagingTemplate);
        token = UUID.randomUUID();
    }

    @Test
    void destinationsFollowTokenConvention() {
        assertThat(TelemetryWsService.telemetryDestination(token))
                .isEqualTo("/topic/telemetry." + token);
        assertThat(TelemetryWsService.riskDestination(token))
                .isEqualTo("/topic/risk." + token);
        assertThat(TelemetryWsService.alertsDestination(token))
                .isEqualTo("/topic/alerts." + token);
    }

    @Test
    void publishProcessed_sendsToTelemetryTopic() {
        ProcessedMessage message = TestFixtures.processed(token, true, 0.9, false, 0.1, "NORMAL");
        service.publishProcessed(message);
        verify(messagingTemplate).convertAndSend("/topic/telemetry." + token, message);
    }

    @Test
    void publishRisk_sendsToRiskTopic() {
        RiskStatusPayload payload = new RiskStatusPayload(token, "NORMAL", 0.1, 0.7, 0.9, true);
        service.publishRisk(payload);
        verify(messagingTemplate).convertAndSend("/topic/risk." + token, payload);
    }

    @Test
    void publishAlert_sendsToAlertsTopic() {
        OffsetDateTime now = OffsetDateTime.now();
        AlertResponse alert = new AlertResponse(
                UUID.randomUUID(),
                UUID.randomUUID(),
                "ARRHYTHMIA",
                0.9,
                120,
                40,
                20,
                0.8,
                false,
                now,
                now,
                1,
                0.9
        );
        service.publishAlert(alert, token);
        verify(messagingTemplate).convertAndSend("/topic/alerts." + token, alert);
    }
}
