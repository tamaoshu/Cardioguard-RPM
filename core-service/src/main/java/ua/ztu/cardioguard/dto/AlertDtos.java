package ua.ztu.cardioguard.dto;

import java.time.OffsetDateTime;
import java.util.UUID;

public final class AlertDtos {

    private AlertDtos() {
    }

    public record AlertResponse(
            UUID id,
            UUID patientId,
            String detectedClass,
            double confidence,
            double hrBpm,
            double sdnnMs,
            double rmssdMs,
            double sqiScore,
            boolean acknowledged,
            OffsetDateTime createdAt,
            OffsetDateTime lastTriggeredAt,
            int triggerCount,
            double maxConfidence
    ) {
    }
}
