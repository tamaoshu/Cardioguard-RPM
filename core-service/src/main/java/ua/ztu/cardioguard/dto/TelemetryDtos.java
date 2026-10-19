package ua.ztu.cardioguard.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import java.util.List;
import java.util.Map;
import java.util.UUID;

public final class TelemetryDtos {

    private TelemetryDtos() {
    }

    public record GeneratorParams(
            Double bpm,
            String rhythmType,
            Double noiseLevel,
            Boolean baselineDrift,
            String profile
    ) {
    }

    public record ControlRequest(
            @NotBlank String command,
            String mode,
            @Valid GeneratorParams params
    ) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record WaveformChunk(List<Double> raw, List<Double> filtered) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record AnalysisBlock(
            boolean windowReady,
            double hrBpm,
            double sdnnMs,
            double rmssdMs,
            double sqi,
            String predictedClass,
            Map<String, Double> probabilities,
            String groundTruthClass,
            Boolean isMatch,
            double inferenceLatencyMs,
            boolean alertBlocked
    ) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record ProcessedMessage(
            UUID telemetryToken,
            long timestampMs,
            WaveformChunk waveformChunk,
            AnalysisBlock analysis,
            String signalSource
    ) {
    }

    public record RiskStatusPayload(
            UUID telemetryToken,
            String riskStatus,
            double pArrhythmia,
            double threshold,
            double sqi,
            boolean windowReady
    ) {
    }
}
