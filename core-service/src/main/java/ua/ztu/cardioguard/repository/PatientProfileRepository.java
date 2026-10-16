package ua.ztu.cardioguard.repository;

import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;
import ua.ztu.cardioguard.domain.PatientProfile;

public interface PatientProfileRepository extends JpaRepository<PatientProfile, UUID> {

    List<PatientProfile> findByAssignedDoctorIdOrderByCreatedAtDesc(UUID doctorId);

    Optional<PatientProfile> findByIdAndAssignedDoctorId(UUID id, UUID doctorId);

    Optional<PatientProfile> findByTelemetryToken(UUID telemetryToken);

    boolean existsByTelemetryToken(UUID telemetryToken);

    @Query(value = """
            SELECT pgp_sym_encrypt(CAST(:plaintext AS text), CAST(:key AS text))
            """, nativeQuery = true)
    byte[] encrypt(@Param("plaintext") String plaintext, @Param("key") String key);

    @Query(value = """
            SELECT pgp_sym_decrypt(CAST(:cipher AS bytea), CAST(:key AS text))
            """, nativeQuery = true)
    String decrypt(@Param("cipher") byte[] cipher, @Param("key") String key);
}
