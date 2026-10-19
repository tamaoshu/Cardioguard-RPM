package ua.ztu.cardioguard.security;

import jakarta.servlet.http.HttpServletRequest;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.UUID;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.reflect.MethodSignature;
import org.springframework.http.HttpStatus;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.AuditLog;
import ua.ztu.cardioguard.repository.AuditLogRepository;

@Aspect
@Component
public class AuditAspect {

    private final AuditLogRepository auditLogRepository;

    public AuditAspect(AuditLogRepository auditLogRepository) {
        this.auditLogRepository = auditLogRepository;
    }

    @Around("@annotation(auditable)")
    public Object around(ProceedingJoinPoint pjp, Auditable auditable) throws Throwable {
        String status = "SUCCESS";
        try {
            return pjp.proceed();
        } catch (AccessDeniedException | ResponseStatusException ex) {
            if (ex instanceof ResponseStatusException rse
                    && rse.getStatusCode() == HttpStatus.FORBIDDEN) {
                status = "FORBIDDEN";
            } else if (ex instanceof AccessDeniedException) {
                status = "FORBIDDEN";
            } else {
                status = "ERROR";
            }
            throw ex;
        } catch (Throwable ex) {
            status = "ERROR";
            throw ex;
        } finally {
            persist(auditable, pjp, status);
        }
    }

    private void persist(Auditable auditable, ProceedingJoinPoint pjp, String status) {
        AuditLog log = new AuditLog();
        log.setActorUserId(currentUserId());
        log.setActionType(auditable.action());
        log.setTargetResourceId(resolveTarget(auditable, pjp));
        log.setIpAddress(clientIp());
        log.setStatus(status);
        log.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        auditLogRepository.save(log);
    }

    private UUID currentUserId() {
        Authentication auth = SecurityContextHolder.getContext().getAuthentication();
        if (auth != null && auth.getPrincipal() instanceof UserPrincipal principal) {
            return principal.getId();
        }
        return null;
    }

    private String resolveTarget(Auditable auditable, ProceedingJoinPoint pjp) {
        String paramName = auditable.targetParam();
        if (paramName == null || paramName.isBlank()) {
            return null;
        }
        MethodSignature signature = (MethodSignature) pjp.getSignature();
        String[] names = signature.getParameterNames();
        Object[] args = pjp.getArgs();
        if (names == null) {
            return null;
        }
        for (int i = 0; i < names.length; i++) {
            if (paramName.equals(names[i]) && args[i] != null) {
                return String.valueOf(args[i]);
            }
        }
        return null;
    }

    private String clientIp() {
        ServletRequestAttributes attrs =
                (ServletRequestAttributes) RequestContextHolder.getRequestAttributes();
        if (attrs == null) {
            return "unknown";
        }
        HttpServletRequest request = attrs.getRequest();
        String forwarded = request.getHeader("X-Forwarded-For");
        if (forwarded != null && !forwarded.isBlank()) {
            return forwarded.split(",")[0].trim();
        }
        return request.getRemoteAddr() != null ? request.getRemoteAddr() : "unknown";
    }
}
