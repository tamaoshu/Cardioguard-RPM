package ua.ztu.cardioguard.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import ua.ztu.cardioguard.domain.AuditLog;
import ua.ztu.cardioguard.repository.AuditLogRepository;

class AuditLogServiceTest {

    @Test
    void write_nullIp_defaultsToUnknown() {
        AuditLogRepository repository = mock(AuditLogRepository.class);
        when(repository.save(any(AuditLog.class))).thenAnswer(inv -> inv.getArgument(0));
        AuditLogService service = new AuditLogService(repository);

        service.write(UUID.randomUUID(), "ACT", "target", null, "SUCCESS");

        ArgumentCaptor<AuditLog> captor = ArgumentCaptor.forClass(AuditLog.class);
        verify(repository).save(captor.capture());
        assertThat(captor.getValue().getIpAddress()).isEqualTo("unknown");
    }
}
