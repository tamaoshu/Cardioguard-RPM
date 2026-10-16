package ua.ztu.cardioguard.repository;

import org.springframework.data.jpa.repository.JpaRepository;
import ua.ztu.cardioguard.domain.AuditLog;

public interface AuditLogRepository extends JpaRepository<AuditLog, Long> {
}
