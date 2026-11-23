package ua.ztu.cardioguard.support;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

public final class PostgresTestSupport {

    public static final String CONTAINER_NAME = "cardioguard-core-test-pg";
    public static final int HOST_PORT = 55432;
    public static final String JDBC_URL =
            "jdbc:postgresql://localhost:" + HOST_PORT + "/cardioguard";
    public static final String USERNAME = "cardioguard";
    public static final String PASSWORD = "cardioguard_test";

    private static volatile boolean started;

    private PostgresTestSupport() {
    }

    public static synchronized void ensureStarted() {
        if (started && isPortOpen()) {
            return;
        }
        if (!isDockerAvailable()) {
            throw new IllegalStateException(
                    "Docker CLI is unavailable. Start Docker Desktop to run integration tests.");
        }
        stopQuietly();
        Path schema = resolveSchemaInit();
        List<String> command = new ArrayList<>();
        command.add("docker");
        command.add("run");
        command.add("-d");
        command.add("--rm");
        command.add("--name");
        command.add(CONTAINER_NAME);
        command.add("-e");
        command.add("POSTGRES_DB=cardioguard");
        command.add("-e");
        command.add("POSTGRES_USER=" + USERNAME);
        command.add("-e");
        command.add("POSTGRES_PASSWORD=" + PASSWORD);
        command.add("-p");
        command.add(HOST_PORT + ":5432");
        command.add("-v");
        command.add(schema.toAbsolutePath() + ":/docker-entrypoint-initdb.d/01-schema.sql:ro");
        command.add("postgres:16-alpine");

        run(command, 60);
        waitUntilReady(Duration.ofSeconds(60));
        started = true;
        Runtime.getRuntime().addShutdownHook(new Thread(PostgresTestSupport::stopQuietly));
    }

    public static synchronized void stopQuietly() {
        try {
            run(List.of("docker", "rm", "-f", CONTAINER_NAME), 20);
        } catch (Exception ignored) {

        }
        started = false;
    }

    private static Path resolveSchemaInit() {
        Path fromModule = Path.of("src", "test", "resources", "schema-init.sql");
        if (Files.isRegularFile(fromModule)) {
            return fromModule.toAbsolutePath().normalize();
        }
        Path fromClasspathRoot = Path.of("core-service", "src", "test", "resources", "schema-init.sql");
        if (Files.isRegularFile(fromClasspathRoot)) {
            return fromClasspathRoot.toAbsolutePath().normalize();
        }
        throw new IllegalStateException("schema-init.sql not found for Postgres test container");
    }

    private static boolean isDockerAvailable() {
        try {
            Process process = new ProcessBuilder("docker", "version", "--format", "{{.Server.Version}}")
                    .redirectErrorStream(true)
                    .start();
            boolean finished = process.waitFor(20, TimeUnit.SECONDS);
            return finished && process.exitValue() == 0;
        } catch (Exception ex) {
            return false;
        }
    }

    private static void waitUntilReady(Duration timeout) {
        long deadline = System.nanoTime() + timeout.toNanos();
        Exception last = null;
        while (System.nanoTime() < deadline) {
            if (isPortOpen()) {
                try {
                    Process process = new ProcessBuilder(
                                    "docker",
                                    "exec",
                                    CONTAINER_NAME,
                                    "pg_isready",
                                    "-U",
                                    USERNAME,
                                    "-d",
                                    "cardioguard")
                            .redirectErrorStream(true)
                            .start();
                    if (process.waitFor(10, TimeUnit.SECONDS) && process.exitValue() == 0) {
                        return;
                    }
                } catch (Exception ex) {
                    last = ex;
                }
            }
            try {
                Thread.sleep(500);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while waiting for Postgres", ie);
            }
        }
        throw new IllegalStateException("Postgres test container did not become ready", last);
    }

    private static boolean isPortOpen() {
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress("localhost", HOST_PORT), 500);
            return true;
        } catch (IOException ex) {
            return false;
        }
    }

    private static void run(List<String> command, long timeoutSeconds) {
        try {
            Process process = new ProcessBuilder(command)
                    .redirectErrorStream(true)
                    .start();
            boolean finished = process.waitFor(timeoutSeconds, TimeUnit.SECONDS);
            String output = new String(process.getInputStream().readAllBytes());
            if (!finished) {
                process.destroyForcibly();
                throw new IllegalStateException("Timed out running: " + command);
            }
            if (process.exitValue() != 0 && !command.contains("rm")) {
                throw new IllegalStateException(
                        "Command failed (" + process.exitValue() + "): " + command + "\n" + output);
            }
        } catch (IOException | InterruptedException ex) {
            if (ex instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            throw new IllegalStateException("Failed running: " + command, ex);
        }
    }
}
