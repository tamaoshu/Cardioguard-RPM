package ua.ztu.cardioguard.dto;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import java.util.UUID;

public final class PatientDtos {

    private PatientDtos() {
    }

    public record CreatePatientRequest(
            @NotBlank String fullName,
            String medicalHistory,
            @NotNull @Min(1900) @Max(2100) Integer birthYear,
            @NotBlank String biologicalSex,
            @Min(20) @Max(95) Double alertThreshold
    ) {
    }

    public record UpdateThresholdRequest(
            @NotNull @Min(20) @Max(95) Double alertThreshold
    ) {
    }

    public record PatientResponse(
            UUID id,
            UUID telemetryToken,
            String fullName,
            String medicalHistory,
            int birthYear,
            String biologicalSex,
            double alertThreshold,
            UUID assignedDoctorId
    ) {
    }

    public record PatientSummaryResponse(
            UUID id,
            UUID telemetryToken,
            String fullName,
            double alertThreshold,
            int birthYear,
            String biologicalSex
    ) {
    }
}
