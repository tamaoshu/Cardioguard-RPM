package ua.ztu.cardioguard.repository;

import java.time.OffsetDateTime;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.User;

public interface ClinicalAlertRepository extends JpaRepository<ClinicalAlert, UUID> {

    List<ClinicalAlert> findByPatientIdOrderByCreatedAtDesc(UUID patientId);

    List<ClinicalAlert> findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(
            UUID patientId,
            OffsetDateTime since
    );

    Optional<ClinicalAlert> findTopByPatientIdOrderByLastTriggeredAtDesc(UUID patientId);

    Optional<ClinicalAlert> findByIdAndPatientId(UUID id, UUID patientId);

    @Modifying(clearAutomatically = true, flushAutomatically = true)
    @Query("""
            UPDATE ClinicalAlert a
            SET a.lastTriggeredAt = CASE WHEN :lastTriggeredAt > a.lastTriggeredAt THEN :lastTriggeredAt ELSE a.lastTriggeredAt END,
                a.triggerCount = a.triggerCount + 1,
                a.confidence = :confidence,
                a.maxConfidence = CASE WHEN :confidence > a.maxConfidence THEN :confidence ELSE a.maxConfidence END,
                a.hrBpm = :hrBpm,
                a.sdnnMs = :sdnnMs,
                a.rmssdMs = :rmssdMs,
                a.sqiScore = :sqiScore,
                a.detectedClass = :detectedClass
            WHERE a.id = :id
            """)
    int recordRepeatTrigger(
            @Param("id") UUID id,
            @Param("lastTriggeredAt") OffsetDateTime lastTriggeredAt,
            @Param("confidence") double confidence,
            @Param("hrBpm") double hrBpm,
            @Param("sdnnMs") double sdnnMs,
            @Param("rmssdMs") double rmssdMs,
            @Param("sqiScore") double sqiScore,
            @Param("detectedClass") String detectedClass
    );

    @Modifying(clearAutomatically = true, flushAutomatically = true)
    @Query("""
            UPDATE ClinicalAlert a
            SET a.acknowledged = true,
                a.acknowledgedBy = :user
            WHERE a.id = :id AND a.patient.id = :patientId
            """)
    int markAcknowledged(
            @Param("id") UUID id,
            @Param("patientId") UUID patientId,
            @Param("user") User user
    );

    long deleteByPatientId(UUID patientId);
}
