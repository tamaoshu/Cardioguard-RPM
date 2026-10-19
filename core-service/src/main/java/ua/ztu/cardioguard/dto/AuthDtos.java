package ua.ztu.cardioguard.dto;

import jakarta.validation.constraints.Email;
import jakarta.validation.constraints.NotBlank;

public final class AuthDtos {

    private AuthDtos() {
    }

    public record LoginRequest(
            @Email @NotBlank String email,
            @NotBlank String password
    ) {
    }

    public record LoginResponse(
            String accessToken,
            long expiresInSeconds,
            String tokenType,
            String role,
            String email,
            String fullName
    ) {
    }
}
