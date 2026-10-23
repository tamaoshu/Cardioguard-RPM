package ua.ztu.cardioguard.repository;

import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.springframework.data.jpa.repository.JpaRepository;
import ua.ztu.cardioguard.domain.PatientProfile;

public interface PatientProfileRepository extends JpaRepository<PatientProfile, UUID> {

    List<PatientProfile> findByAssignedDoctorIdOrderByCreatedAtDesc(UUID doctorId);

    Optional<PatientProfile> findByIdAndAssignedDoctorId(UUID id, UUID doctorId);

    Optional<PatientProfile> findByTelemetryToken(UUID telemetryToken);

    boolean existsByTelemetryToken(UUID telemetryToken);
}
