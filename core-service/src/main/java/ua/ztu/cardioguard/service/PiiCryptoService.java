package ua.ztu.cardioguard.service;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import ua.ztu.cardioguard.config.CardioguardProperties;

@Service
public class PiiCryptoService {

    private final JdbcTemplate jdbcTemplate;
    private final String encryptionKey;

    public PiiCryptoService(JdbcTemplate jdbcTemplate, CardioguardProperties properties) {
        this.jdbcTemplate = jdbcTemplate;
        this.encryptionKey = properties.piiEncryptionKey();
    }

    public byte[] encrypt(String plaintext) {
        if (plaintext == null) {
            return null;
        }
        return jdbcTemplate.queryForObject(
                "SELECT pgp_sym_encrypt(?, ?)",
                byte[].class,
                plaintext,
                encryptionKey
        );
    }

    public String decrypt(byte[] cipher) {
        if (cipher == null || cipher.length == 0) {
            return null;
        }
        return jdbcTemplate.queryForObject(
                "SELECT pgp_sym_decrypt(?, ?)",
                String.class,
                cipher,
                encryptionKey
        );
    }
}
