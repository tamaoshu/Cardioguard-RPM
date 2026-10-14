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
        Seed seed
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

    public record Alert(double preAlertFloor, int consecutiveWindows, double sqiMin) {
    }

    public record Seed(
            boolean enabled,
            String doctorEmail,
            String doctorPassword,
            String doctorName,
            String patientFullName,
            UUID patientTelemetryToken
    ) {
    }
}
