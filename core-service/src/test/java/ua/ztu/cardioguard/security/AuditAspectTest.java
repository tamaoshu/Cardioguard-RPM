package ua.ztu.cardioguard.security;

import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.lang.reflect.Method;
import java.util.UUID;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.reflect.MethodSignature;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.service.AuditLogService;
import ua.ztu.cardioguard.support.TestFixtures;

class AuditAspectTest {

    private AuditLogService auditLogService;
    private AuditAspect aspect;

    @BeforeEach
    void setUp() {
        auditLogService = mock(AuditLogService.class);
        aspect = new AuditAspect(auditLogService);
        SecurityContextHolder.clearContext();
        RequestContextHolder.resetRequestAttributes();
    }

    @AfterEach
    void tearDown() {
        SecurityContextHolder.clearContext();
        RequestContextHolder.resetRequestAttributes();
    }

    @Auditable(action = "TEST_ACTION", targetParam = "patientId")
    public void sample(UUID patientId) {
    }

    @Auditable(action = "NO_TARGET")
    public void sampleNoTarget() {
    }

    private ProceedingJoinPoint joinPoint(UUID patientId) throws NoSuchMethodException {
        ProceedingJoinPoint pjp = mock(ProceedingJoinPoint.class);
        MethodSignature signature = mock(MethodSignature.class);
        Method method = getClass().getMethod("sample", UUID.class);
        when(pjp.getSignature()).thenReturn(signature);
        when(signature.getMethod()).thenReturn(method);
        when(signature.getParameterNames()).thenReturn(new String[]{"patientId"});
        when(pjp.getArgs()).thenReturn(new Object[]{patientId});
        return pjp;
    }

    @Test
    void around_success_writesSuccess() throws Throwable {
        User doctor = TestFixtures.user(UUID.randomUUID(), "d@t.l", Role.ROLE_DOCTOR);
        SecurityContextHolder.getContext().setAuthentication(
                new UsernamePasswordAuthenticationToken(
                        TestFixtures.principal(doctor), null, TestFixtures.principal(doctor).getAuthorities()));
        UUID patientId = UUID.randomUUID();
        ProceedingJoinPoint pjp = joinPoint(patientId);
        when(pjp.proceed()).thenReturn("ok");
        Auditable auditable = getClass().getMethod("sample", UUID.class).getAnnotation(Auditable.class);

        aspect.around(pjp, auditable);

        verify(auditLogService).write(
                eq(doctor.getId()), eq("TEST_ACTION"), eq(patientId.toString()), anyString(), eq("SUCCESS"));
    }

    @Test
    void around_accessDenied_writesForbidden() throws Throwable {
        ProceedingJoinPoint pjp = joinPoint(UUID.randomUUID());
        when(pjp.proceed()).thenThrow(new AccessDeniedException("no"));
        Auditable auditable = getClass().getMethod("sample", UUID.class).getAnnotation(Auditable.class);

        assertThatThrownBy(() -> aspect.around(pjp, auditable))
                .isInstanceOf(AccessDeniedException.class);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), any(), anyString(), eq("FORBIDDEN"));
    }

    @Test
    void around_responseForbidden_andErrorStatuses() throws Throwable {
        ProceedingJoinPoint pjp = joinPoint(UUID.randomUUID());
        Auditable auditable = getClass().getMethod("sample", UUID.class).getAnnotation(Auditable.class);

        doThrow(new ResponseStatusException(HttpStatus.FORBIDDEN, "f")).when(pjp).proceed();
        assertThatThrownBy(() -> aspect.around(pjp, auditable))
                .isInstanceOf(ResponseStatusException.class);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), any(), anyString(), eq("FORBIDDEN"));

        doThrow(new ResponseStatusException(HttpStatus.BAD_REQUEST, "b")).when(pjp).proceed();
        assertThatThrownBy(() -> aspect.around(pjp, auditable))
                .isInstanceOf(ResponseStatusException.class);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), any(), anyString(), eq("ERROR"));
    }

    @Test
    void around_genericThrowable_writesError() throws Throwable {
        ProceedingJoinPoint pjp = joinPoint(UUID.randomUUID());
        Auditable auditable = getClass().getMethod("sample", UUID.class).getAnnotation(Auditable.class);
        doThrow(new IllegalStateException("boom")).when(pjp).proceed();

        assertThatThrownBy(() -> aspect.around(pjp, auditable))
                .isInstanceOf(IllegalStateException.class);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), any(), anyString(), eq("ERROR"));
    }

    @Test
    void around_blankTargetParam_andNonPrincipalAuth() throws Throwable {
        SecurityContextHolder.getContext().setAuthentication(
                new UsernamePasswordAuthenticationToken("anonymous", null));
        ProceedingJoinPoint pjp = mock(ProceedingJoinPoint.class);
        MethodSignature signature = mock(MethodSignature.class);
        when(pjp.getSignature()).thenReturn(signature);
        when(signature.getMethod()).thenReturn(getClass().getMethod("sampleNoTarget"));
        when(signature.getParameterNames()).thenReturn(new String[]{});
        when(pjp.getArgs()).thenReturn(new Object[]{});
        when(pjp.proceed()).thenReturn("ok");
        Auditable auditable = getClass().getMethod("sampleNoTarget").getAnnotation(Auditable.class);

        aspect.around(pjp, auditable);

        verify(auditLogService).write(isNull(), eq("NO_TARGET"), isNull(), anyString(), eq("SUCCESS"));
    }

    @Test
    void around_nullParameterNames_andNullArg_andUnmatchedParam() throws Throwable {
        ProceedingJoinPoint pjp = mock(ProceedingJoinPoint.class);
        MethodSignature signature = mock(MethodSignature.class);
        when(pjp.getSignature()).thenReturn(signature);
        when(signature.getMethod()).thenReturn(getClass().getMethod("sample", UUID.class));
        when(signature.getParameterNames()).thenReturn(null);
        when(pjp.getArgs()).thenReturn(new Object[]{UUID.randomUUID()});
        when(pjp.proceed()).thenReturn("ok");
        Auditable auditable = getClass().getMethod("sample", UUID.class).getAnnotation(Auditable.class);

        aspect.around(pjp, auditable);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), isNull(), anyString(), eq("SUCCESS"));

        when(signature.getParameterNames()).thenReturn(new String[]{"other"});
        when(pjp.getArgs()).thenReturn(new Object[]{UUID.randomUUID()});
        aspect.around(pjp, auditable);
        verify(auditLogService, org.mockito.Mockito.times(2))
                .write(isNull(), eq("TEST_ACTION"), isNull(), anyString(), eq("SUCCESS"));

        when(signature.getParameterNames()).thenReturn(new String[]{"patientId"});
        when(pjp.getArgs()).thenReturn(new Object[]{null});
        aspect.around(pjp, auditable);
        verify(auditLogService, org.mockito.Mockito.times(3))
                .write(isNull(), eq("TEST_ACTION"), isNull(), anyString(), eq("SUCCESS"));
    }

    @Test
    void around_usesForwardedForAndRemoteAddrFallback() throws Throwable {
        MockHttpServletRequest request = new MockHttpServletRequest();
        request.addHeader("X-Forwarded-For", "10.0.0.1, 10.0.0.2");
        RequestContextHolder.setRequestAttributes(new ServletRequestAttributes(request));

        ProceedingJoinPoint pjp = joinPoint(UUID.randomUUID());
        when(pjp.proceed()).thenReturn("ok");
        Auditable auditable = getClass().getMethod("sample", UUID.class).getAnnotation(Auditable.class);

        aspect.around(pjp, auditable);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), any(), eq("10.0.0.1"), eq("SUCCESS"));

        jakarta.servlet.http.HttpServletRequest mocked = mock(jakarta.servlet.http.HttpServletRequest.class);
        when(mocked.getHeader("X-Forwarded-For")).thenReturn("   ");
        when(mocked.getRemoteAddr()).thenReturn(null);
        RequestContextHolder.setRequestAttributes(new ServletRequestAttributes(mocked));
        aspect.around(pjp, auditable);
        verify(auditLogService).write(isNull(), eq("TEST_ACTION"), any(), eq("unknown"), eq("SUCCESS"));
    }

    @Test
    void around_nullTargetParamAnnotation_returnsNullTarget() throws Throwable {
        ProceedingJoinPoint pjp = joinPoint(UUID.randomUUID());
        when(pjp.proceed()).thenReturn("ok");
        Auditable auditable = mock(Auditable.class);
        when(auditable.action()).thenReturn("MOCKED");
        when(auditable.targetParam()).thenReturn(null);

        aspect.around(pjp, auditable);

        verify(auditLogService).write(isNull(), eq("MOCKED"), isNull(), anyString(), eq("SUCCESS"));
    }
}
