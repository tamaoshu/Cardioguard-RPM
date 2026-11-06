package ua.ztu.cardioguard.dto;

import java.time.OffsetDateTime;
import java.util.Map;
import java.util.UUID;

public final class ReportDtos {

    private ReportDtos() {
    }

    public record SoapGenerateRequest(Integer sessionMinutes) {
    }

    public record ReportResponse(
            UUID id,
            UUID patientId,
            UUID doctorId,
            String soapSummaryText,
            Map<String, Object> sessionMetrics,
            String llmSource,
            OffsetDateTime createdAt
    ) {
    }

    public record ReportSummary(
            UUID id,
            UUID patientId,
            OffsetDateTime createdAt
    ) {
    }
}
