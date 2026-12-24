package ua.ztu.cardioguard.config;

import java.util.List;
import java.util.UUID;
import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "cardioguard")
public record CardioguardProperties(
        String piiEncryptionKey,
        Jwt jwt,
        Cors cors,
        Alert alert,
        Seed seed,
        AiDsp aiDsp,
        Influx influx,
        Soap soap
) {
    public record Jwt(
            String secret,
            long accessTokenMinutes,
            long refreshTokenHours,
            String refreshCookieName
    ) {
    }

    public record Cors(List<String> allowedOrigins) {
    }

    public record Alert(
            double preAlertFloor,
            int consecutiveWindows,
            double sqiMin,
            long eventMergeGapSeconds,
            double defaultThreshold
    ) {
    }

    public record SeedPatient(
            String fullName,
            UUID telemetryToken,
            String medicalHistory,
            Integer birthYear,
            String biologicalSex,
            Double alertThreshold
    ) {
    }

    public record Seed(
            boolean enabled,
            String doctorEmail,
            String doctorPassword,
            String doctorName,
            String patientFullName,
            UUID patientTelemetryToken,
            List<SeedPatient> extraPatients
    ) {
    }

    public record AiDsp(String baseUrl, int timeoutMs) {
    }

    public record Influx(
            String url,
            String token,
            String org,
            String bucket
    ) {
    }

    public record Soap(int defaultSessionMinutes) {
    }
}
