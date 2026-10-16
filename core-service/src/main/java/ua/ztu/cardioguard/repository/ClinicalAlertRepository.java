package ua.ztu.cardioguard.repository;

import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.springframework.data.jpa.repository.JpaRepository;
import ua.ztu.cardioguard.domain.ClinicalAlert;

public interface ClinicalAlertRepository extends JpaRepository<ClinicalAlert, UUID> {

    List<ClinicalAlert> findByPatientIdOrderByCreatedAtDesc(UUID patientId);

    Optional<ClinicalAlert> findByIdAndPatientId(UUID id, UUID patientId);
}
