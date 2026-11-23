package ua.ztu.cardioguard.kafka;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.service.AlertService;
import ua.ztu.cardioguard.support.TestFixtures;
import ua.ztu.cardioguard.websocket.TelemetryWsService;

class ProcessedTelemetryConsumerTest {

    private TelemetryWsService telemetryWsService;
    private AlertService alertService;
    private ProcessedTelemetryConsumer consumer;
    private final ObjectMapper objectMapper = new ObjectMapper();

    @BeforeEach
    void setUp() {
        telemetryWsService = mock(TelemetryWsService.class);
        alertService = mock(AlertService.class);
        consumer = new ProcessedTelemetryConsumer(objectMapper, telemetryWsService, alertService);
    }

    @Test
    void onMessage_deserializesAndFansOut() throws Exception {
        ProcessedMessage message = TestFixtures.processed(
                UUID.randomUUID(), true, 0.9, false, 0.2, "NORMAL");
        String json = objectMapper.writeValueAsString(message);

        consumer.onMessage(json);

        verify(telemetryWsService).publishProcessed(any(ProcessedMessage.class));
        verify(alertService).evaluateProcessed(any(ProcessedMessage.class));
    }

    @Test
    void onMessage_invalidJson_isSwallowed() {
        consumer.onMessage("{not-json");
        verify(telemetryWsService, never()).publishProcessed(any());
        verify(alertService, never()).evaluateProcessed(any());
    }
}
