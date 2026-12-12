import { Client, type IMessage, type StompSubscription } from "@stomp/stompjs";
import { getAccessToken } from "../api/http";

export type StompHandler = (body: string) => void;

function resolveWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const token = getAccessToken();
  const base = `${proto}//${window.location.host}/ws`;
  if (!token) return base;
  return `${base}?access_token=${encodeURIComponent(token)}`;
}

export class CardioStompClient {
  private client: Client | null = null;
  private connected = false;
  private readonly pending: Array<() => void> = [];

  connect(): void {
    if (this.client) return;

    const client = new Client({
      brokerURL: resolveWsUrl(),
      reconnectDelay: 2000,
      heartbeatIncoming: 10000,
      heartbeatOutgoing: 10000,
      onConnect: () => {
        this.connected = true;
        while (this.pending.length > 0) {
          const job = this.pending.shift();
          job?.();
        }
      },
      onDisconnect: () => {
        this.connected = false;
      },
      onStompError: () => {
        this.connected = false;
      },
      onWebSocketClose: () => {
        this.connected = false;
      },
    });

    this.client = client;
    client.activate();
  }

  disconnect(): void {
    const client = this.client;
    this.client = null;
    this.connected = false;
    this.pending.length = 0;
    void client?.deactivate();
  }

  isConnected(): boolean {
    return this.connected;
  }

  subscribe(destination: string, handler: StompHandler): () => void {
    let subscription: StompSubscription | null = null;
    let cancelled = false;

    const attach = () => {
      if (cancelled || !this.client?.connected) return;
      subscription = this.client.subscribe(destination, (message: IMessage) => {
        handler(message.body);
      });
    };

    if (this.client?.connected) {
      attach();
    } else {
      this.pending.push(attach);
      this.connect();
    }

    return () => {
      cancelled = true;
      subscription?.unsubscribe();
    };
  }
}

export function telemetryDestination(token: string): string {
  return `/topic/telemetry.${token}`;
}

export function riskDestination(token: string): string {
  return `/topic/risk.${token}`;
}

export function alertsDestination(token: string): string {
  return `/topic/alerts.${token}`;
}

let sharedClient: CardioStompClient | null = null;

export function getSharedStompClient(): CardioStompClient {
  if (!sharedClient) {
    sharedClient = new CardioStompClient();
    sharedClient.connect();
  }
  return sharedClient;
}
