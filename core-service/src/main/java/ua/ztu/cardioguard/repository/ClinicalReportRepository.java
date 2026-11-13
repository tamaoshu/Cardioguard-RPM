package ua.ztu.cardioguard.repository;

import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.springframework.data.jpa.repository.JpaRepository;
import ua.ztu.cardioguard.domain.ClinicalReport;

public interface ClinicalReportRepository extends JpaRepository<ClinicalReport, UUID> {

    List<ClinicalReport> findByPatientIdOrderByCreatedAtDesc(UUID patientId);

    Optional<ClinicalReport> findByIdAndPatientId(UUID id, UUID patientId);

    long deleteByPatientId(UUID patientId);
}
