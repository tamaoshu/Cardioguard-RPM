package ua.ztu.cardioguard.service;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.UUID;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Propagation;
import org.springframework.transaction.annotation.Transactional;
import ua.ztu.cardioguard.domain.AuditLog;
import ua.ztu.cardioguard.repository.AuditLogRepository;

@Service
public class AuditLogService {

    private final AuditLogRepository auditLogRepository;

    public AuditLogService(AuditLogRepository auditLogRepository) {
        this.auditLogRepository = auditLogRepository;
    }

    @Transactional(propagation = Propagation.REQUIRES_NEW)
    public void write(
            UUID actorUserId,
            String actionType,
            String targetResourceId,
            String ipAddress,
            String status
    ) {
        AuditLog entry = new AuditLog();
        entry.setActorUserId(actorUserId);
        entry.setActionType(actionType);
        entry.setTargetResourceId(targetResourceId);
        entry.setIpAddress(ipAddress != null ? ipAddress : "unknown");
        entry.setStatus(status);
        entry.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        auditLogRepository.save(entry);
    }
}
