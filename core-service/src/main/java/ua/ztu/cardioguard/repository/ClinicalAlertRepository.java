package ua.ztu.cardioguard.repository;

import java.time.OffsetDateTime;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.springframework.data.jpa.repository.JpaRepository;
import ua.ztu.cardioguard.domain.ClinicalAlert;

public interface ClinicalAlertRepository extends JpaRepository<ClinicalAlert, UUID> {

    List<ClinicalAlert> findByPatientIdOrderByCreatedAtDesc(UUID patientId);

    List<ClinicalAlert> findByPatientIdAndCreatedAtAfterOrderByCreatedAtAsc(
            UUID patientId,
            OffsetDateTime createdAfter
    );

    Optional<ClinicalAlert> findByIdAndPatientId(UUID id, UUID patientId);

    long deleteByPatientId(UUID patientId);
}
