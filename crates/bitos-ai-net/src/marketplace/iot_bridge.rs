//! Lightweight IoT / ESP32 gateway bridge mode (T-14.6).
//!
//! Bridges constrained sensor devices (simulated ESP32, Serial/MQTT/HTTP
//! gateways) onto the Nostr Marketplace: advertises `kind: 31990` with
//! `service: iot-sensor`, answers `kind: 5000` requests with `kind: 6000`
//! results, and completes either free community or Lightning-paid settlement.

use std::collections::{BTreeMap, VecDeque};

use crate::error::{NetError, NetResult};
use crate::marketplace::settlement::{
    MockPaymentAdapter, PaymentInvoice, PaymentSettlementAdapter,
};
use crate::marketplace::types::{
    PaymentRail, PricingUnit, SERVICE_IOT_SENSOR, ServiceMode, ServicePricing, WorkerProfile,
    WorkerStatus,
};

/// Descriptor for one IoT device/sensor exposed through the bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IotBridgeDevice {
    /// Unique device identifier (e.g. `esp32-greenhouse-01`).
    pub device_id: String,
    /// Marketplace service type (defaults to `iot-sensor`).
    pub service: String,
    /// Hardware class (`esp32`, `rpi-pico`, ...).
    pub hardware_class: String,
    /// Settlement mode (`free` or `paid`; `pool` behaves as paid/free by price).
    pub mode: ServiceMode,
    /// Advertised pricing.
    pub pricing: ServicePricing,
    /// Primary metric served by this device (e.g. `temperature`).
    pub metric: String,
    /// Unit label (e.g. `celsius`, `percent`).
    pub unit: String,
}

impl IotBridgeDevice {
    /// Build a simulated ESP32 sensor descriptor.
    #[must_use]
    pub fn esp32_simulated(
        device_id: impl Into<String>,
        metric: impl Into<String>,
        unit: impl Into<String>,
        mode: ServiceMode,
        price_msats: u64,
    ) -> Self {
        let pricing = if mode == ServiceMode::Free || price_msats == 0 {
            ServicePricing::free()
        } else {
            ServicePricing {
                amount_msats: price_msats,
                unit: PricingUnit::PerRequest,
            }
        };
        Self {
            device_id: device_id.into(),
            service: SERVICE_IOT_SENSOR.to_owned(),
            hardware_class: "esp32".to_owned(),
            mode: if mode == ServiceMode::Free || price_msats == 0 {
                ServiceMode::Free
            } else {
                mode
            },
            pricing,
            metric: metric.into(),
            unit: unit.into(),
        }
    }

    /// Validate device advertisement fields.
    pub fn validate(&self) -> NetResult<()> {
        if self.device_id.trim().is_empty() {
            return Err(NetError::Marketplace(
                "IoT device_id must not be empty".into(),
            ));
        }
        if self.service.trim().is_empty() {
            return Err(NetError::Marketplace(
                "IoT device service must not be empty".into(),
            ));
        }
        if self.hardware_class.trim().is_empty() {
            return Err(NetError::Marketplace(
                "IoT device hardware_class must not be empty".into(),
            ));
        }
        if self.metric.trim().is_empty() {
            return Err(NetError::Marketplace(
                "IoT device metric must not be empty".into(),
            ));
        }
        if self.mode == ServiceMode::Free && self.pricing.unit != PricingUnit::Free {
            return Err(NetError::Marketplace(
                "free IoT devices must advertise free pricing".into(),
            ));
        }
        if self.mode != ServiceMode::Free
            && (self.pricing.unit == PricingUnit::Free || self.pricing.amount_msats == 0)
        {
            return Err(NetError::Marketplace(
                "paid IoT devices must advertise a positive price".into(),
            ));
        }
        Ok(())
    }
}

/// One sensor reading returned by an [`IotSensorSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct IotReading {
    pub device_id: String,
    pub metric: String,
    pub value: f64,
    pub unit: String,
    pub timestamp_ms: u64,
}

/// Pluggable sensor transport abstraction (simulated, Serial, MQTT, local HTTP).
pub trait IotSensorSource {
    /// Read `metric` from `device_id`.
    fn read(&mut self, device_id: &str, metric: &str) -> NetResult<IotReading>;
}

/// Deterministic simulated ESP32 sensor used by offline tests and `--role bridge` demos.
#[derive(Debug, Clone)]
pub struct SimulatedEsp32Sensor {
    device_id: String,
    metric: String,
    unit: String,
    sequence: u64,
    base_value: f64,
    step: f64,
    queued: VecDeque<IotReading>,
}

impl SimulatedEsp32Sensor {
    /// Create a deterministic sensor emitting `base_value + step * sequence`.
    #[must_use]
    pub fn new(
        device_id: impl Into<String>,
        metric: impl Into<String>,
        unit: impl Into<String>,
    ) -> Self {
        Self {
            device_id: device_id.into(),
            metric: metric.into(),
            unit: unit.into(),
            sequence: 0,
            base_value: 21.5,
            step: 0.5,
            queued: VecDeque::new(),
        }
    }

    /// Override the initial simulated value and per-read step (for tests).
    #[must_use]
    pub fn with_curve(mut self, base_value: f64, step: f64) -> Self {
        self.base_value = base_value;
        self.step = step;
        self
    }

    /// Queue an explicit reading to return on the next `read` call.
    pub fn push_reading(&mut self, value: f64, unit: impl Into<String>, timestamp_ms: u64) {
        self.queued.push_back(IotReading {
            device_id: self.device_id.clone(),
            metric: self.metric.clone(),
            value,
            unit: unit.into(),
            timestamp_ms,
        });
    }
}

impl IotSensorSource for SimulatedEsp32Sensor {
    fn read(&mut self, device_id: &str, metric: &str) -> NetResult<IotReading> {
        if device_id != self.device_id {
            return Err(NetError::Marketplace(format!(
                "simulated ESP32 `{}` cannot serve unknown device `{device_id}`",
                self.device_id
            )));
        }
        if metric != self.metric {
            return Err(NetError::Marketplace(format!(
                "simulated ESP32 `{}` does not expose metric `{metric}` (supported: {})",
                self.device_id, self.metric
            )));
        }
        if let Some(reading) = self.queued.pop_front() {
            return Ok(reading);
        }
        let sequence = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        Ok(IotReading {
            device_id: self.device_id.clone(),
            metric: self.metric.clone(),
            value: self.base_value + self.step * sequence as f64,
            unit: self.unit.clone(),
            timestamp_ms: sequence.saturating_mul(1_000),
        })
    }
}

/// Response produced by the bridge for one sensor request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IotBridgeResponse {
    pub request_id: String,
    pub device_id: String,
    pub metric: String,
    pub output_text: String,
    pub mode: ServiceMode,
    pub free: bool,
    pub paid_msats: u64,
    pub invoice: Option<PaymentInvoice>,
}

/// Completed (or pending) settlement record for an IoT request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IotSettlement {
    pub request_id: String,
    pub device_id: String,
    pub mode: ServiceMode,
    pub free: bool,
    pub paid_msats: u64,
    pub invoice: Option<String>,
    pub payment_hash: Option<String>,
    pub settled: bool,
}

#[derive(Debug, Clone)]
struct PendingInvoice {
    device_id: String,
    invoice: PaymentInvoice,
}

/// Lightweight IoT gateway bridge generic over a payment settlement adapter.
pub struct IotBridge<P: PaymentSettlementAdapter = MockPaymentAdapter> {
    devices: BTreeMap<String, IotBridgeDevice>,
    source: Box<dyn IotSensorSource>,
    payments: P,
    pending_invoices: BTreeMap<String, PendingInvoice>,
    settlements: Vec<IotSettlement>,
}

impl<P: PaymentSettlementAdapter> std::fmt::Debug for IotBridge<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IotBridge")
            .field("devices", &self.devices.keys().collect::<Vec<_>>())
            .field("pending_invoices", &self.pending_invoices.len())
            .field("settlements", &self.settlements.len())
            .field("adapter", &self.payments.adapter_name())
            .finish_non_exhaustive()
    }
}

impl<P: PaymentSettlementAdapter> IotBridge<P> {
    /// Create an empty bridge with a sensor source and payment adapter.
    pub fn new(source: Box<dyn IotSensorSource>, payments: P) -> Self {
        Self {
            devices: BTreeMap::new(),
            source,
            payments,
            pending_invoices: BTreeMap::new(),
            settlements: Vec::new(),
        }
    }

    /// Register (or replace) an IoT device descriptor.
    pub fn register_device(&mut self, device: IotBridgeDevice) -> NetResult<()> {
        device.validate()?;
        self.devices.insert(device.device_id.clone(), device);
        Ok(())
    }

    /// Look up a registered device.
    #[must_use]
    pub fn device(&self, device_id: &str) -> Option<&IotBridgeDevice> {
        self.devices.get(device_id)
    }

    /// All registered devices sorted by `device_id`.
    #[must_use]
    pub fn devices(&self) -> Vec<&IotBridgeDevice> {
        let mut out: Vec<&IotBridgeDevice> = self.devices.values().collect();
        out.sort_by(|a, b| a.device_id.cmp(&b.device_id));
        out
    }

    /// Borrow the payment adapter (e.g. to mark mock invoices paid in tests).
    pub fn payment_adapter_mut(&mut self) -> &mut P {
        &mut self.payments
    }

    /// Completed IoT settlements in completion order.
    #[must_use]
    pub fn settlements(&self) -> &[IotSettlement] {
        &self.settlements
    }

    /// Build a generalized [`WorkerProfile`] advertising this device on the marketplace API.
    pub fn worker_profile(&self, device_id: &str, worker_id: &str) -> NetResult<WorkerProfile> {
        let device = self
            .devices
            .get(device_id)
            .ok_or_else(|| NetError::Marketplace(format!("unknown IoT device `{device_id}`")))?;
        Ok(WorkerProfile {
            worker_id: worker_id.to_owned(),
            models: Vec::new(),
            quantizations: Vec::new(),
            vram_mb: 0,
            ram_mb: 64,
            compute_score: 10.0,
            latency_ms: 50.0,
            price_msats_per_1k_tokens: if device.mode == ServiceMode::Free {
                0
            } else {
                device.pricing.amount_msats
            },
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 0,
            reliability_bps: 9_000,
            service_types: vec![device.service.clone()],
            mode: device.mode,
            pricing: device.pricing,
            hardware_class: device.hardware_class.clone(),
        })
    }

    fn select_device(&self, device_id: Option<&str>) -> NetResult<IotBridgeDevice> {
        if let Some(device_id) = device_id {
            return self
                .devices
                .get(device_id)
                .cloned()
                .ok_or_else(|| NetError::Marketplace(format!("unknown IoT device `{device_id}`")));
        }
        if self.devices.len() == 1 {
            return self
                .devices
                .values()
                .next()
                .cloned()
                .ok_or_else(|| NetError::Marketplace("no IoT devices registered".into()));
        }
        Err(NetError::Marketplace(
            "IoT request must specify a `device` param when multiple devices are registered".into(),
        ))
    }

    /// Execute a sensor request and prepare free or Lightning-paid settlement.
    pub fn handle_request(
        &mut self,
        device_id: Option<&str>,
        metric: Option<&str>,
        request_id: &str,
        bid_msats: u64,
    ) -> NetResult<IotBridgeResponse> {
        if request_id.trim().is_empty() {
            return Err(NetError::Marketplace(
                "IoT request_id must not be empty".into(),
            ));
        }
        let device = self.select_device(device_id)?;
        if device.service != SERVICE_IOT_SENSOR {
            return Err(NetError::Marketplace(format!(
                "device `{}` is not an `iot-sensor` service",
                device.device_id
            )));
        }
        let metric = metric.unwrap_or(&device.metric);
        let reading = self.source.read(&device.device_id, metric)?;
        if !reading.value.is_finite() {
            return Err(NetError::Marketplace(format!(
                "IoT device `{}` returned a non-finite sensor value",
                device.device_id
            )));
        }
        let output_text = format!(
            "{{\"device_id\":\"{}\",\"metric\":\"{}\",\"value\":{:.2},\"unit\":\"{}\",\"ts_ms\":{}}}",
            reading.device_id, reading.metric, reading.value, reading.unit, reading.timestamp_ms
        );
        let free = device.mode == ServiceMode::Free
            || device.pricing.unit == PricingUnit::Free
            || device.pricing.amount_msats == 0;
        if free {
            let settlement = IotSettlement {
                request_id: request_id.to_owned(),
                device_id: device.device_id.clone(),
                mode: device.mode,
                free: true,
                paid_msats: 0,
                invoice: None,
                payment_hash: None,
                settled: true,
            };
            self.settlements.push(settlement);
            return Ok(IotBridgeResponse {
                request_id: request_id.to_owned(),
                device_id: device.device_id,
                metric: reading.metric,
                output_text,
                mode: device.mode,
                free: true,
                paid_msats: 0,
                invoice: None,
            });
        }

        let amount_msats = device.pricing.amount_msats;
        if bid_msats > 0 && bid_msats < amount_msats {
            return Err(NetError::Marketplace(format!(
                "IoT bid {bid_msats} msats is below device `{}` price {amount_msats} msats",
                device.device_id
            )));
        }
        let invoice = self.payments.create_invoice(
            amount_msats,
            &format!("iot-sensor {} job {request_id}", device.device_id),
        )?;
        self.pending_invoices.insert(
            request_id.to_owned(),
            PendingInvoice {
                device_id: device.device_id.clone(),
                invoice: invoice.clone(),
            },
        );
        Ok(IotBridgeResponse {
            request_id: request_id.to_owned(),
            device_id: device.device_id,
            metric: reading.metric,
            output_text,
            mode: device.mode,
            free: false,
            paid_msats: amount_msats,
            invoice: Some(invoice),
        })
    }

    /// Confirm settlement for `request_id`: free requests are already settled;
    /// paid requests are verified via the payment adapter.
    pub fn confirm_settlement(&mut self, request_id: &str) -> NetResult<Option<IotSettlement>> {
        if let Some(settled) = self
            .settlements
            .iter()
            .find(|settlement| settlement.request_id == request_id)
        {
            return Ok(Some(settled.clone()));
        }
        let Some(pending) = self.pending_invoices.get(request_id).cloned() else {
            return Ok(None);
        };
        if !self
            .payments
            .verify_payment(&pending.invoice.payment_hash)?
        {
            return Ok(None);
        }
        self.pending_invoices.remove(request_id);
        let settlement = IotSettlement {
            request_id: request_id.to_owned(),
            device_id: pending.device_id,
            mode: ServiceMode::Paid,
            free: false,
            paid_msats: pending.invoice.amount_msats,
            invoice: Some(pending.invoice.invoice),
            payment_hash: Some(pending.invoice.payment_hash),
            settled: true,
        };
        self.settlements.push(settlement.clone());
        Ok(Some(settlement))
    }
}

#[cfg(feature = "nostr")]
mod nostr_bridge {
    use crate::error::{NetError, NetResult};
    use crate::marketplace::iot_bridge::{IotBridge, IotBridgeResponse};
    use crate::marketplace::settlement::PaymentSettlementAdapter;
    use crate::marketplace::types::SERVICE_IOT_SENSOR;
    use crate::nostr::discovery::{NodeCapability, NodeStatus};
    use crate::nostr::dvm::{
        DvmKinds, DvmPayment, DvmRequestSpec, DvmResult, DvmTextRequest, KIND_DVM_GENERAL_REQUEST,
    };
    use crate::nostr::event::NostrEvent;
    use crate::nostr::keys::NostrKeypair;
    use crate::nostr::keys::to_hex;
    use crate::nostr::nip44::x25519_pubkey;

    /// Outcome of handling one `kind: 5000` IoT job request.
    #[derive(Debug, Clone)]
    pub struct IotBridgeOutcome {
        pub request_id: String,
        pub service: String,
        pub response: IotBridgeResponse,
        /// Signed `kind: 6000` result event ready for relay publication.
        pub result_event: NostrEvent,
    }

    impl<P: PaymentSettlementAdapter> IotBridge<P> {
        /// Build a `kind: 31990` capability event advertising this IoT device.
        pub fn advertise_event(
            &self,
            keys: &NostrKeypair,
            device_id: &str,
        ) -> NetResult<NostrEvent> {
            let device = self.device(device_id).ok_or_else(|| {
                NetError::Marketplace(format!("unknown IoT device `{device_id}`"))
            })?;
            let capability = NodeCapability {
                node_pubkey: keys.pubkey_hex(),
                models: Vec::new(),
                quantizations: Vec::new(),
                vram_mb: 0,
                ram_mb: 64,
                price_msats_per_1k_tokens: if device.mode == crate::marketplace::ServiceMode::Free {
                    0
                } else {
                    device.pricing.amount_msats
                },
                p2p_ticket: None,
                x25519_pubkey_hex: Some(to_hex(&x25519_pubkey(keys))),
                status: NodeStatus::Online,
                updated_at: 0,
                service_types: vec![device.service.clone()],
                mode: device.mode,
                pricing: device.pricing,
                hardware_class: device.hardware_class.clone(),
            };
            capability.to_signed_event(keys)
        }

        /// Parse and answer a `kind: 5000` IoT sensor request, producing a signed `kind: 6000` result.
        pub fn handle_dvm_request_event(
            &mut self,
            keys: &NostrKeypair,
            request_event: &NostrEvent,
        ) -> NetResult<IotBridgeOutcome> {
            if request_event.kind != KIND_DVM_GENERAL_REQUEST {
                return Err(NetError::Nostr(format!(
                    "IoT bridge expects kind {KIND_DVM_GENERAL_REQUEST}, got {}",
                    request_event.kind
                )));
            }
            if !request_event.verify_id()? {
                return Err(NetError::Nostr(
                    "IoT bridge rejected request with invalid event id".into(),
                ));
            }
            let request =
                DvmTextRequest::from_event_with_kind(request_event, KIND_DVM_GENERAL_REQUEST)?;
            if request.service != SERVICE_IOT_SENSOR {
                return Err(NetError::Marketplace(format!(
                    "IoT bridge only serves `{SERVICE_IOT_SENSOR}`, got `{}`",
                    request.service
                )));
            }
            let device_id = request.params.get("device").map(String::as_str);
            let metric = request.params.get("metric").map(String::as_str);
            let response =
                self.handle_request(device_id, metric, &request.event_id, request.bid_msats)?;
            let payment = response
                .invoice
                .as_ref()
                .map(|invoice| DvmPayment::bolt11(&invoice.invoice));
            let result_event = DvmResult::build_event_with_payment(
                keys,
                &request.event_id,
                &request.client_pubkey,
                &response.output_text,
                payment.as_ref(),
                DvmKinds::GENERAL.result,
            )?;
            Ok(IotBridgeOutcome {
                request_id: request.event_id,
                service: request.service,
                response,
                result_event,
            })
        }

        /// Build a generalized request event for tests/clients targeting an IoT bridge.
        pub fn build_iot_request_event(
            client_keys: &NostrKeypair,
            device_id: &str,
            metric: &str,
            bid_msats: u64,
            provider_pubkey: Option<&str>,
        ) -> NetResult<NostrEvent> {
            let spec = DvmRequestSpec::new(SERVICE_IOT_SENSOR, format!("read {metric}"))
                .with_bid_msats(bid_msats)
                .with_param("device", device_id)
                .with_param("metric", metric);
            DvmTextRequest::build_general_event(
                client_keys,
                &spec,
                provider_pubkey,
                DvmKinds::GENERAL.request,
            )
        }
    }
}

#[cfg(feature = "nostr")]
pub use nostr_bridge::IotBridgeOutcome;

#[cfg(test)]
mod tests {
    use super::*;

    fn device(mode: ServiceMode, price: u64) -> IotBridgeDevice {
        IotBridgeDevice::esp32_simulated("esp32-01", "temperature", "celsius", mode, price)
    }

    #[test]
    fn simulated_sensor_free_bridge_reads_and_settles() {
        let mut bridge = IotBridge::new(
            Box::new(SimulatedEsp32Sensor::new(
                "esp32-01",
                "temperature",
                "celsius",
            )),
            MockPaymentAdapter::new(7),
        );
        bridge
            .register_device(device(ServiceMode::Free, 0))
            .unwrap();
        let profile = bridge.worker_profile("esp32-01", "bridge-pubkey").unwrap();
        assert_eq!(profile.service_types, vec![SERVICE_IOT_SENSOR.to_owned()]);
        assert_eq!(profile.hardware_class, "esp32");
        assert_eq!(profile.mode, ServiceMode::Free);
        assert_eq!(profile.pricing, ServicePricing::free());
        profile.validate().unwrap();

        let response = bridge
            .handle_request(Some("esp32-01"), Some("temperature"), "req-free", 0)
            .unwrap();
        assert!(response.free);
        assert_eq!(response.paid_msats, 0);
        assert!(response.invoice.is_none());
        assert!(response.output_text.contains("\"value\":21.50"));
        let settled = bridge.confirm_settlement("req-free").unwrap().unwrap();
        assert!(settled.settled);
        assert!(settled.free);
        assert_eq!(settled.paid_msats, 0);
    }

    #[test]
    fn paid_bridge_requires_bid_and_confirms_lightning_payment() {
        let mut bridge = IotBridge::new(
            Box::new(SimulatedEsp32Sensor::new(
                "esp32-01",
                "temperature",
                "celsius",
            )),
            MockPaymentAdapter::new(8),
        );
        bridge
            .register_device(device(ServiceMode::Paid, 50))
            .unwrap();
        let err = bridge
            .handle_request(Some("esp32-01"), None, "req-low", 10)
            .unwrap_err();
        assert!(err.to_string().contains("below device"), "{err}");

        let response = bridge
            .handle_request(Some("esp32-01"), None, "req-paid", 50)
            .unwrap();
        assert!(!response.free);
        assert_eq!(response.paid_msats, 50);
        let invoice = response.invoice.clone().unwrap();
        assert_eq!(invoice.amount_msats, 50);
        assert!(bridge.confirm_settlement("req-paid").unwrap().is_none());
        bridge
            .payment_adapter_mut()
            .mark_invoice_paid(&invoice.payment_hash)
            .unwrap();
        let settled = bridge.confirm_settlement("req-paid").unwrap().unwrap();
        assert!(settled.settled);
        assert!(!settled.free);
        assert_eq!(settled.paid_msats, 50);
        assert_eq!(settled.invoice.as_deref(), Some(invoice.invoice.as_str()));
    }

    #[cfg(feature = "nostr")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn simulated_esp32_advertises_answers_kind5000_and_settles_free_or_paid() {
        use crate::marketplace::ServiceMode as Mode;
        use crate::nostr::discovery::{CapabilityQuery, NodeCapability};
        use crate::nostr::dvm::{DvmKinds, DvmPayment, DvmResult, KIND_DVM_GENERAL_RESULT};
        use crate::nostr::keys::NostrKeypair;

        let provider_keys = NostrKeypair::generate_seeded(900);
        let client_keys = NostrKeypair::generate_seeded(901);

        let mut bridge = IotBridge::new(
            Box::new(SimulatedEsp32Sensor::new(
                "esp32-greenhouse",
                "temperature",
                "celsius",
            )),
            MockPaymentAdapter::new(9),
        );
        bridge
            .register_device(IotBridgeDevice::esp32_simulated(
                "esp32-greenhouse",
                "temperature",
                "celsius",
                Mode::Free,
                0,
            ))
            .unwrap();

        // 1. Advertise kind 31990 with service=iot-sensor, free mode, hardware=esp32.
        let ad = bridge
            .advertise_event(&provider_keys, "esp32-greenhouse")
            .unwrap();
        assert_eq!(ad.kind, 31990);
        assert!(ad.verify_id().unwrap());
        let capability = NodeCapability::from_event(&ad).unwrap();
        assert_eq!(
            capability.service_types,
            vec![SERVICE_IOT_SENSOR.to_owned()]
        );
        assert_eq!(capability.mode, Mode::Free);
        assert_eq!(capability.hardware_class, "esp32");
        assert!(capability.matches(&CapabilityQuery {
            service: Some(SERVICE_IOT_SENSOR.to_owned()),
            mode: Some(Mode::Free),
            hardware_class: Some("esp32".to_owned()),
            ..CapabilityQuery::default()
        }));

        let mut paid_bridge = IotBridge::new(
            Box::new(SimulatedEsp32Sensor::new(
                "esp32-paid",
                "humidity",
                "percent",
            )),
            MockPaymentAdapter::new(10),
        );
        paid_bridge
            .register_device(IotBridgeDevice::esp32_simulated(
                "esp32-paid",
                "humidity",
                "percent",
                Mode::Paid,
                75,
            ))
            .unwrap();
        let paid_ad = paid_bridge
            .advertise_event(&provider_keys, "esp32-paid")
            .unwrap();
        let paid_cap = NodeCapability::from_event(&paid_ad).unwrap();
        assert_eq!(paid_cap.mode, Mode::Paid);
        assert_eq!(paid_cap.pricing.amount_msats, 75);
        assert_eq!(paid_cap.pricing.unit, PricingUnit::PerRequest);

        // 2. Free kind 5000 request -> kind 6000 result with no payment challenge.
        let free_request = IotBridge::<MockPaymentAdapter>::build_iot_request_event(
            &client_keys,
            "esp32-greenhouse",
            "temperature",
            0,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        assert_eq!(free_request.kind, DvmKinds::GENERAL.request);
        let outcome = bridge
            .handle_dvm_request_event(&provider_keys, &free_request)
            .unwrap();
        assert_eq!(outcome.service, SERVICE_IOT_SENSOR);
        assert!(outcome.response.free);
        assert_eq!(outcome.result_event.kind, KIND_DVM_GENERAL_RESULT);
        assert!(outcome.result_event.verify_id().unwrap());
        assert!(
            DvmPayment::from_event(&outcome.result_event)
                .unwrap()
                .is_none()
        );
        let parsed_result =
            DvmResult::from_event_with_kind(&outcome.result_event, KIND_DVM_GENERAL_RESULT)
                .unwrap();
        assert_eq!(parsed_result.output_text, outcome.response.output_text);
        assert!(
            parsed_result
                .output_text
                .contains("\"metric\":\"temperature\"")
        );
        let settled = bridge
            .confirm_settlement(&outcome.request_id)
            .unwrap()
            .unwrap();
        assert!(settled.free);
        assert_eq!(settled.paid_msats, 0);

        // 3. Paid kind 5000 request -> kind 6000 result carrying BOLT11 invoice -> paid settlement.
        let paid_request = IotBridge::<MockPaymentAdapter>::build_iot_request_event(
            &client_keys,
            "esp32-paid",
            "humidity",
            75,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let paid_outcome = paid_bridge
            .handle_dvm_request_event(&provider_keys, &paid_request)
            .unwrap();
        assert!(!paid_outcome.response.free);
        assert_eq!(paid_outcome.response.paid_msats, 75);
        let invoice = paid_outcome.response.invoice.clone().unwrap();
        let challenge = DvmPayment::from_event(&paid_outcome.result_event)
            .unwrap()
            .unwrap();
        assert_eq!(challenge.payload, invoice.invoice);
        assert!(
            paid_bridge
                .confirm_settlement(&paid_outcome.request_id)
                .unwrap()
                .is_none()
        );
        paid_bridge
            .payment_adapter_mut()
            .mark_invoice_paid(&invoice.payment_hash)
            .unwrap();
        let paid_settled = paid_bridge
            .confirm_settlement(&paid_outcome.request_id)
            .unwrap()
            .unwrap();
        assert!(paid_settled.settled);
        assert!(!paid_settled.free);
        assert_eq!(paid_settled.paid_msats, 75);
        assert_eq!(bridge.settlements().len(), 1);
        assert_eq!(paid_bridge.settlements().len(), 1);
    }
}
