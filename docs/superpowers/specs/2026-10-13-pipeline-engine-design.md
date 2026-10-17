# Alt Proje 1 — Çekirdek Pipeline Motoru: Tasarım Dokümanı

- **Tarih:** 2026-10-13
- **Durum:** Taslak — kullanıcı incelemesi bekleniyor
- **Çalışma adı:** paket `dmodel`, komut satırı aracı `dmodel` (isim sonradan değiştirilebilir)

---

## 0. Proje bağlamı

### 0.1 Amaç

Bir sinir ağının katmanlarını aynı yerel ağdaki (LAN) birden fazla bilgisayara dağıtarak **pipeline parallelism** ile eğiten, açık kaynak bir orkestrasyon aracı. Proje aynı zamanda bir **tez/makale** çalışmasıdır.

- **Birincil kullanım:** Hiçbir makineye tek başına sığmayan hazır bir modeli (ör. Hugging Face, LoRA ile) birkaç sıradan bilgisayarda birlikte **fine-tune** etmek.
- **İkincil kullanım:** Kullanıcının kendi yazdığı modeli sıfırdan eğitmek. Pratikte büyük modeller için aylar süreceğinden ikincildir; ancak geliştirme ve test aracı olarak birincil öneme sahiptir.
- **Hedef ortam:** Ev, ofis veya okul laboratuvarında aynı LAN'daki birkaç bilgisayar. İnternet üzerinden çalışma hedef değildir (gerekirse Tailscale/WireGuard gibi bir VPN ile kod değişmeden yapılabilir).

### 0.2 Alt projeler

| # | Alt proje | Çıktı |
|---|---|---|
| **1** | **Çekirdek pipeline motoru** (bu doküman) | Kullanıcının blok listesi olarak yazdığı bir modeli birkaç makinede eğiten sistem |
| 2 | Fine-tune katmanı | Hugging Face adaptörleri (GPT-2, Llama ailesi), makine başına kısmi ağırlık yükleme, LoRA, fp16/bf16, LoRA birleştirip HF formatında dışa aktarma, basit dağıtık `generate` |
| 3 | Tez katkıları | **K1:** Ajanla üretilen, doğrulayıcıyla garanti altına alınan model bölme adaptörleri. **K2:** Ölçüme dayalı (ajansız, DP), farklı güçteki makinelere ve LoRA'ya duyarlı bölme |

Sıra: 1 → 2 → (3'teki K1 ve K2 paralel). Alt proje 1, 2 ve 3'ün ihtiyaç duyduğu kancaları (bkz. §10) baştan içerir.

### 0.3 Tez kararı (B seçeneği)

İki ana katkı, blok listesi üzerinden birbirine bağlanır:

```
                 K1 (ajanlı)                              K2 (ajansız)
          ┌──────────────────────────┐      ┌───────────────────────────────────┐
 model ──▶│  Ajan  ──▶  Doğrulayıcı  │─────▶│  Profiler ──▶ maliyetler ──▶  DP  │──▶ bölme planı ──▶ eğitim
 kodu     │  "nereden kesilebilir?"  │ blok │       "nereden kesilmeli?"        │
          └──────────────────────────┘ list.└───────────────────────────────────┘
           geliştirme sırasında, bir kez      her eğitimden önce, saniyeler içinde
```

- Ajan **asla eğitim sırasında çalışmaz**; ürettiği adaptör doğrulanıp repoya normal kod olarak girer.
- K1 kapsamı: yalnızca HF decoder-only (causal LM) modeller. Değerlendirme: bilinen ~10–15 aile + ezberlenemeyecek modeller (ajanın bilgi kesim tarihinden sonra çıkmış mimariler, bizim yazdığımız modeller, isimleri değiştirilmiş kod).
- K1 tıkanırsa tez K2 ile ayakta kalır.

### 0.4 Geliştirme ortamı kısıtları

- Tek geliştirme makinesi: Windows 11, Ryzen 7 6800H, 15 GB RAM, RTX 3060 Laptop (6 GB).
- NCCL Windows'ta yok → iletişim katmanı kendi TCP protokolümüz.
- Çok makineli testler: aynı bilgisayarda birden fazla süreç (localhost) ve Docker/WSL ile Linux konteynerleri.
- İleride okul laboratuvarında gerçek çok makineli deneme ihtimali var.

---

## 1. Alt proje 1'in amacı ve başarı kriterleri

**Amaç:** Kullanıcının blok listesi olarak tanımladığı bir PyTorch modelini, 2–4 worker'a bölüp senkron pipeline ile eğiten; tek bilgisayarda (localhost) ve gerçek LAN'da **aynı kod yoluyla** çalışan motor.

**Başarı kriterleri** (her biri bir testle doğrulanır, bkz. §8):

1. **Eşdeğerlik:** Aynı model, aynı seed ve aynı global batch ile pipeline eğitimi (2–4 stage, M = 1–8, GPipe ve 1F1B) tek süreçli eğitimle CPU fp32'de aynı sonucu verir: kayıp, tüm gradyanlar ve N adım sonraki ağırlıklar, aynı mikro-batch'lerle biriktiren referansla **bit bit** eşittir; biriktiren referans da tam batch eğitimiyle `torch.testing.assert_close` varsayılan fp32 toleransları içinde eşittir (SGD ile; ayrıntı §4.11).
2. **Çalışma modları:** `launch-local` ile tek bilgisayarda 3 süreçte, Docker Compose ile 3 Linux konteynerinde ve Windows + Linux karışık ortamda eğitim tamamlanır.
3. **Hata ve devam:** Bir worker adımın ortasında öldürüldüğünde iş temiz şekilde durur; son checkpoint'ten devam edilen eğitimin sonucu kesintisiz eğitimle eşdeğerdir.
4. **Ölçüm:** Her çalıştırma bir sonuç klasörü üretir (adım başına metrikler + Perfetto'da açılabilen zaman çizelgesi).
5. **CI:** Birim, eşdeğerlik ve localhost entegrasyon testleri GitHub Actions'ta Linux ve Windows üzerinde CPU ile geçer.

---

## 2. Kapsam

**Kapsam içinde:**
- Blok listesi model sözleşmesi, `meta` cihazda bellek harcamadan yapı çıkarma
- Bölme planı: parametre sayısına göre eşit bölme ve elle verilen sınırlar
- Kendi asyncio TCP taşıma katmanı (kontrol + veri), paylaşılan token ile kimlik doğrulama
- Senkron pipeline; GPipe ve 1F1B zamanlamaları
- Koordinatör, worker, stage çalıştırıcı
- Bağlı ağırlıklar (stage'ler arası), isteğe bağlı global gradyan normu kırpma
- CPU ve CUDA cihazları
- Checkpoint / devam, hata tespiti ve temiz durdurma
- Ölçüm, kayıt, Chrome Trace dışa aktarımı
- Eşdeğerlik karşılaştırma aracı (K1'in doğrulayıcısının temeli)
- CLI: `coordinator`, `worker`, `launch-local`; TOML yapılandırma
- Örnek model: küçük bir GPT tarzı transformer

**Kapsam dışı (bu alt projede):**
- Hugging Face adaptörleri, LoRA, fp16/bf16 karma hassasiyet, dışa aktarma, dağıtık `generate` → Alt proje 2
- Profiler, DP bölme algoritması, ajan → Alt proje 3
- Asenkron pipeline (PipeDream), interleaved / zero-bubble zamanlamalar
- Data parallelism ile hibrit kullanım
- Elastik eğitim (bir makine düşünce kalanlarla devam)
- İnternet / NAT traversal / şifreleme (VPN ile çözülür)
- Çok kullanıcılı dağıtık çıkarım servisi
- Otomatik graf çıkarma (torch.fx / torch.export)

---

## 3. Mimari genel bakış

```
                    ┌───────────────────────┐
                    │     KOORDİNATÖR       │   kayıt, bölme planı,
                    │    (orkestratör)      │   adım yönetimi, izleme, ölçüm toplama
                    └───┬────────┬────────┬─┘
     KONTROL KATMANI    │        │        │    küçük JSON mesajları
     ───────────────────┼────────┼────────┼──
               ┌────────▼─┐  ┌───▼──────┐  ┌──▼───────┐
               │ Worker A │─▶│ Worker B │─▶│ Worker C │   ara çıktılar (+ etiketler) →
               │ Stage 0  │◀─│ Stage 1  │◀─│ Stage 2  │   ← gradyanlar
               └──────────┘  └──────────┘  └──────────┘
     VERİ KATMANI: büyük tensörler, ikili, worker'dan worker'a doğrudan
```

**İlkeler:**
- Tensörler **asla** koordinatörden geçmez.
- Ağdan **asla pickle** ile veri alınmaz; tensörler ham bayt + açık başlıkla taşınır.
- Localhost modu ile gerçek LAN modu aynı kodu çalıştırır; yalnızca adresler değişir.
- Senkron pipeline: her adım sonunda tüm mikro-batch'ler bitmeden ağırlık güncellenmez → tek makinedeki eğitimle matematiksel olarak eşdeğer.

| Bileşen | Sorumluluk |
|---|---|
| `spec` | Model sözleşmesi (`ModelSpec`), `meta` cihazda blok bilgisi çıkarma, blok inşası |
| `partition` | Bölme planı veri yapısı ve v1 stratejileri; Alt proje 3'ün DP'si buraya takılır |
| `transport` | Mesaj formatı, tensör (de)serileştirme, asyncio TCP, bellek içi test taşıyıcısı, posta kutusu, kimlik doğrulama |
| `schedule` | Saf zamanlama fonksiyonları (GPipe, 1F1B) ve simülatör |
| `stage` | Bir stage'in ileri/geri geçişi, optimizer adımı |
| `worker` | Koordinatöre bağlanma, stage'i kurma ve çalıştırma, kalp atışı |
| `coordinator` | Kayıt, planlama, dağıtım, adım yönetimi, checkpoint koordinasyonu, hata yönetimi |
| `checkpoint` | Blok bazlı kayıt/yükleme, manifest |
| `metrics` | Olay kaydı, saat senkronu, metrik dosyaları, trace dışa aktarımı |
| `verify` | Eşdeğerlik karşılaştırma aracı |
| `cli`, `config` | Komut satırı ve TOML yapılandırma |

---

## 4. Bileşen tasarımları

### 4.1 Model sözleşmesi (`ModelSpec`)

Model, **sıralı bloklar** olarak tanımlanır. Her blok bir önceki bloğun çıktısını girdi olarak alır. Kesme noktaları yalnızca bloklar arasıdır.

```python
class ModelSpec(Protocol):
    def num_blocks(self) -> int: ...
    def build_block(self, index: int) -> nn.Module: ...
    def loss(self, output, labels) -> torch.Tensor: ...
    def tied_parameters(self) -> list[list[tuple[int, str]]]:   # opsiyonel, varsayılan []
        ...
```

Kullanıcı tarafında örnek:

```python
# examples/tiny_gpt/model.py
class TinyGPTSpec:
    def __init__(self, cfg): self.cfg = cfg
    def num_blocks(self):    return self.cfg["n_layers"] + 2          # embedding + bloklar + çıkış
    def build_block(self, i):
        if i == 0:                      return Embedding(self.cfg)
        if i == self.num_blocks() - 1:  return LMHead(self.cfg)
        return TransformerBlock(self.cfg)
    def loss(self, logits, labels):
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())

def spec(cfg): return TinyGPTSpec(cfg)
```

> **Sohbetteki taslaktan fark:** Sohbette `build_blocks(cfg) -> list` biçimi konuşulmuştu. Spec'te **blok başına inşa** (`build_block(i)`) seçildi. Nedeni: her worker yalnızca kendi bloklarını *gerçekten* inşa edebilsin ve rastgele başlatma blok başına seed ile deterministik olsun (aşağıda). Liste döndüren biçimde bir worker'ın tüm modeli inşa etmesi gerekirdi.

**Bloklar arası sözleşme:**
- Bir blok `Tensor` veya `tuple[Tensor, ...]` alır ve döndürür. Ağa giden budur.
- Kayan noktalı (floating) tensörler gradyan taşır; tamsayı tensörler (ör. token id'leri, maske) gradyansız "yolcu" olarak geçer.

**Yapı çıkarma (`meta` cihaz):** Koordinatör her blok için `with torch.device("meta"): spec.build_block(i)` çalıştırır. Ağırlıklar için bellek ayrılmaz. Buradan `BlockInfo(index, param_count, param_bytes, param_names)` listesi çıkar; bölme planı bu listeyi kullanır.

**Gerçek inşa ve deterministik başlatma:** Worker kendi blokları için:
```python
torch.manual_seed(base_seed + i)        # blok başına seed
block = spec.build_block(i).to(device)
```
Tek süreçli referans eğitim de **aynı yardımcı fonksiyonla** (blok başına seed) kurulur. Böylece hangi bölme planı kullanılırsa kullanılsın başlangıç ağırlıkları aynıdır — eşdeğerlik testinin ön koşulu.

**Bağlı ağırlıklar:** `tied_parameters()` örn. `[[(0, "tok_emb.weight"), (9, "head.weight")]]` döndürür.
- Grup üyeleri aynı stage'deyse: parametreler aynı `nn.Parameter` nesnesine bağlanır.
- Farklı stage'lerdeyse: (1) başlangıçta en küçük blok indeksine sahip stage değeri diğerlerine gönderir; (2) her adımda optimizer adımından önce ilgili stage'ler gradyanlarını veri katmanı üzerinden karşılıklı gönderip stage sırasıyla toplar. Gradyanı olmayan kopya boş mesaj gönderir ve toplama katılmaz; hiçbir kopyada gradyan yoksa gradyan `None` kalır (tek süreçteki ortak parametreyle aynı; ör. LoRA'da dondurulmuş bağlı embedding'e sahte sıfır gradyan verilmez). Böylece kopyalar her zaman eşit kalır.

**Kod dağıtımı:** Model kodu ağdan gönderilmez. Kullanıcının modül dosyası her makinede bulunmalıdır (ör. aynı repo klonlanır). Kayıt sırasında sürümler (Python major.minor, torch, dmodel + kaynak parmak izi, bayt sırası) karşılaştırılır; uyuşmazlık kaydı reddeder. Kod özeti (§12) `assign` ile gönderilir; worker kendi kopyasıyla karşılaştırır ve fark varsa eğitim başlamadan çalıştırma durur.

### 4.2 Bölme planı (`partition`)

```python
@dataclass(frozen=True)
class StageAssignment:
    stage_id: int
    worker_id: str
    block_start: int      # dahil
    block_end: int        # hariç

@dataclass(frozen=True)
class PartitionPlan:
    stages: list[StageAssignment]     # stage_id sırasıyla

class Partitioner(Protocol):
    def plan(self, blocks: list[BlockInfo], workers: list[WorkerInfo]) -> PartitionPlan: ...
```

- **v1 stratejileri:**
  - `equal_params`: en kalabalık stage'in parametre sayısını en aza indiren ardışık bölme. Bu klasik "doğrusal bölme" problemidir ve küçük bir DP ile kesin çözülür (K2 aynı yapıyı ölçülmüş maliyetlerle genelleştirir).
  - `manual`: config'teki sınırlar, ör. `[0, 4, 7, 10]`.
- **Worker → stage eşleşmesi (v1):** `partition.worker_order` verilmişse o sıra (worker adlarıyla), verilmemişse kayıt sırası.
- **Doğrulama:** aralıklar ardışık, boşluksuz, tüm blokları kapsıyor ve hiçbir stage boş değil.
- Alt proje 3'ün DP bölücüsü aynı `Partitioner` arayüzünü uygular.

### 4.3 Taşıma katmanı (`transport`)

**Mesaj formatı** (kontrol ve veri katmanı için ortak):

```
┌──────────┬─────────┬────────┬──────────────┬───────────────┬────────────────┬──────────────┐
│ magic 4B │ ver 1B  │ tip 1B │ başlık uz. 4B│ yük uzun. 8B  │ JSON başlık    │ ham yük      │
│ "DMDL"   │         │        │ (uint32 LE)  │ (uint64 LE)   │ (UTF-8)        │ (tensör bayt)│
└──────────┴─────────┴────────┴──────────────┴───────────────┴────────────────┴──────────────┘
```

- **Kontrol mesajları:** yalnızca JSON başlık, yük boş.
- **Tensör mesajları:** JSON başlık örneği:
  ```json
  {"kind": "act", "step": 12, "mb": 3,
   "tensors": [{"dtype": "float32", "shape": [4, 128, 256], "nbytes": 524288}],
   "aux":     [{"dtype": "int64",   "shape": [4, 128],      "nbytes": 4096}]}
  ```
  Yük, tensörlerin ardışık (contiguous) CPU baytlarının birleşimidir. `aux` alanı etiketler gibi bloklara girmeyen yolcu tensörler içindir. Her yönlendirilen mesaj posta kutusu anahtarını başlıkta `"key"` listesi olarak taşır (ör. `["act", 12, 3]`).
- **Çözme:** `torch.frombuffer(...).reshape(shape)`; izin verilen `dtype` beyaz listesi dışındaki her şey reddedilir. Bayt sırası little-endian; el sıkışmada kontrol edilir.
- **Sınırlar:** Yapılandırılabilir azami mesaj boyutu (varsayılan 2 GiB) — bozuk/kötü niyetli başlıklara karşı.

**Kimlik doğrulama:** Bağlantı açılınca sunucu rastgele bir `nonce` gönderir; istemci `HMAC-SHA256(token, nonce)` ile cevap verir. Token config'e yazılmaz, ortam değişkeninden okunur (`DMODEL_TOKEN`). Şifreleme kapsam dışıdır.

**İş parçacığı modeli:**
- Her süreçte bir **IO iş parçacığı** kendi asyncio döngüsünü çalıştırır: bağlantıları kabul eder, gelen mesajları çözüp posta kutusuna koyar, giden mesajları gönderir.
- **Hesaplama** ana iş parçacığında, düz senkron PyTorch koduyla yürür. PyTorch ağır işlemlerde GIL'i bıraktığı için ağ trafiği hesaplamayla üst üste biner.
- GPU tensörleri gönderilmeden önce CPU'ya (pinned bellek) kopyalanır, alınınca hedef cihaza taşınır.

**Arayüz:**

```python
class Transport(Protocol):
    def send(self, peer: str, msg: Message) -> None: ...      # bloklamaz; IO thread'e kuyruklar
    @property
    def mailbox(self) -> Mailbox: ...

class Mailbox:
    def get(self, key: tuple, timeout: float) -> Message: ... # thread-safe; zaman aşımında hata
```

Posta kutusu anahtarı: `(kind, step, mb)` — örn. `("act", 12, 3)`, `("grad", 12, 3)`. Kilitlenme (deadlock) olmaz çünkü alma işlemi arka planda sürekli çalışır.

**Uygulamalar:** `TcpTransport` (gerçek) ve `MemoryTransport` (testler için bellek içi kuyruklar, aynı arayüz).

**Bağlantı topolojisi:** Her worker veri katmanı için bir port dinler. Koordinatör planı dağıtırken her stage'e komşularının (önceki/sonraki) adresini verir; bağlı ağırlık grubu olan stage'ler de birbirine bağlanır. Worker'lar koordinatöre bağlanır (koordinatör dinler).

### 4.4 Zamanlayıcı (`schedule`)

```python
@dataclass(frozen=True)
class Action:
    kind: Literal["F", "B"]
    mb: int

def gpipe(num_stages: int, stage_id: int, num_microbatches: int) -> list[Action]: ...
def one_f_one_b(num_stages: int, stage_id: int, num_microbatches: int) -> list[Action]: ...
def simulate(schedules: list[list[Action]], f_cost: list[float], b_cost: list[float]) -> SimResult: ...
```

- **GPipe:** tüm `F`'ler, ardından tüm `B`'ler.
- **1F1B:** stage `s` için ısınma `S − s − 1` ileri; ardından bir ileri/bir geri; sonunda kalan geriler.
- **`simulate`:** stage başına maliyetlerle zaman çizelgesini, toplam süreyi, boşta kalma oranını ve stage başına en yüksek eşzamanlı mikro-batch sayısını hesaplar. Testlerde ve tez deneylerinde kullanılır.

Örnek (S = 3, M = 4, birim maliyet):

```
GPipe                                  1F1B
S0: F1 F2 F3 F4 ·  ·  ·  ·  B1 B2 B3 B4    S0: F1 F2 F3 ·  ·  B1 F4 B2 ·  B3 ·  B4
S1: ·  F1 F2 F3 F4 ·  ·  B1 B2 B3 B4 ·     S1: ·  F1 F2 ·  B1 F3 B2 F4 B3 ·  B4 ·
S2: ·  ·  F1 F2 F3 F4 B1 B2 B3 B4 ·  ·     S2: ·  ·  F1 B1 F2 B2 F3 B3 F4 B4 ·  ·
Boşta kalma oranı: (S−1)/(M+S−1) = %33     Aynı oran; S0 en fazla 3 (=S) mikro-batch tutar (GPipe: 4 = M)
```

### 4.5 Stage çalıştırıcı (`stage`)

Durum: sahip olunan bloklar (`nn.Sequential`), optimizer, isteğe bağlı LR scheduler, mikro-batch başına saklanan `(girdi, çıktı)` ve son stage için kayıplar.

**`F(mb)`:**
1. Girdi: stage 0 ise veri yükleyicinin mikro-batch'i; değilse `mailbox.get(("act", step, mb))`. İlk stage dışındaki kayan noktalı girdilerde `requires_grad_()`.
2. `out = blocks(girdi)`
3. Son stage ise `loss = spec.loss(out, labels) / M`; değilse `send(next, ("act", step, mb), out.detach(), aux=labels)`.
4. `(girdi, out)` geri geçiş için saklanır.

**`B(mb)`:**
1. Son stage ise `loss.backward()`; değilse `grad = mailbox.get(("grad", step, mb))` ve `torch.autograd.backward(out, grad)`.
2. İlk stage değilse girdinin gradyanları `send(prev, ("grad", step, mb), …)`. Gönderen, `act` başlığında her çıktı için `"requires_grad"` bayrağını yollar (çıktının autograd geçmişi var mı); alıcı **yalnızca işaretli** tensörleri `requires_grad` yapar ve bloklara bunların bir **kopyasını** verir (blok başındaki `ReLU(inplace=True)` gibi yerinde işlemler, gradyan isteyen bir yaprak tensör üzerinde hata verirdi). Böylece kayan noktalı sabitler (ör. float attention maskesi) için ne geri hesaplama ne trafik oluşur. Geri geçişte yalnızca **gerçekten gradyan almış** olanların gradyanı gönderilir ve başlıktaki `"indices"` listesi hangileri olduğunu söyler. Böylece kaybı etkilemeyen bir çıktının parametreleri, tek süreçli eğitimdeki gibi `grad = None` kalır (sıfır gradyan göndermek AdamW'de farklı davranışa yol açardı).
3. Saklanan tensörler serbest bırakılır.

**Adım sonu:**
1. Bağlı ağırlık gradyanlarının toplanması (varsa).
2. `max_grad_norm` ayarlıysa: stage yerel gradyan kare toplamını koordinatöre gönderir → koordinatör toplayıp global normu döner → stage'ler aynı katsayıyla kırpar.
3. `optimizer.step()`, `scheduler.step()` (varsa), `zero_grad()`.
4. Son stage adım kaybını (M mikro-batch toplamı) koordinatöre bildirir.

### 4.6 Veri yükleme

- Kullanıcı `data.fn` ile `batches(model_cfg, seed, global_batch) -> Iterator[tuple[inputs, labels]]` sağlar; her eleman bir **global batch**tir (`model_cfg` = `[model].config`; global batch boyutu yapılandırmadan gelir).
- Yalnızca stage 0 veri okur; global batch 0. boyut boyunca M mikro-batch'e bölünür (global batch M'ye tam bölünmelidir).
- Etiketler aktivasyonlarla `aux` olarak taşınır (ör. 4×128 int64 ≈ 4 KB; ihmal edilebilir).
- Checkpoint'te tüketilen batch sayısı saklanır; devamda o kadar batch atlanır (v1 için basit ve yeterli).

### 4.7 Koordinatör (`coordinator`)

**Durum makinesi:**

```
WAITING_FOR_WORKERS → PLANNING → DEPLOYING → DRY_RUN → TRAINING ⇄ CHECKPOINTING → DONE
          │               │           │          │           │
          └───────────────┴───────────┴──────────┴───────────┴──────────▶ ABORTED
```

- **WAITING_FOR_WORKERS:** Kayıtları kabul eder: worker kimliği, host adı, cihaz ve bellek, sürümler, kod özeti, veri katmanı adresi. Kayıt sırasında **saat farkı** ölçülür (Cristian yöntemi: birkaç ping, en kısa gidiş-dönüş seçilir). `expected_workers` sayısına ulaşınca devam.
- **PLANNING:** `meta` cihazda `BlockInfo` listesini çıkarır, `Partitioner` ile plan yapar, planı `plan.json` olarak yazar.
- **DEPLOYING:** Her worker'a atamasını, komşu adreslerini ve çalışma ayarlarını gönderir; worker'lar blokları inşa edip komşulara bağlanınca `READY` der. Checkpoint'ten devam ediliyorsa yükleme bu aşamada yapılır.
- **DRY_RUN:** **(Aşama C1'de uygulandı; ayrıntı §13.)** İlk batch ile tam bir deneme adımı çalıştırılır: ileri, geri ve `lr = 0` ile optimizer adımı (optimizer durumlarının belleği de ölçülsün diye; `lr = 0` iken SGD/Adam/AdamW ağırlıkları değiştirmez). Ardından gradyanlar sıfırlanır, optimizer yeniden kurulur, RNG durumları ve veri okuyucu deneme öncesine döndürülür; böylece deneme adımı eğitim sonucunu etkilemez. Bellek yetersizliği (OOM) veya başka bir hata hangi stage'de olduğu belirtilerek raporlanır.
- **TRAINING:** Koordinatör **her adımı yönetir**: `STEP k` → stage'ler zamanlamayı çalıştırır → (gerekirse global norm alışverişi) → `DONE k` (+ kayıp, metrikler). Adım başına bir kontrol gidiş-dönüşü (milisaniyeler) adım süresinin (saniyeler) yanında ihmal edilebilir; adım sınırında checkpoint ve durdurma kolaylaşır.
- **CHECKPOINTING:** Her `checkpoint.every_steps` adımda; bkz. §4.9.

### 4.8 Worker (`worker`)

```
dmodel worker --name lab-pc-1 --coordinator 192.168.1.10:29500 --listen 0.0.0.0:29501 --device cuda:0
```

1. Koordinatöre bağlanır, kimlik doğrular, kayıt olur (ad — varsayılan host adı —, donanım, sürümler, kod özeti). Aynı adla ikinci kayıt reddedilir.
2. Atamayı alır; kullanıcı modülünü içe aktarır, kendi bloklarını inşa eder, optimizer'ı kurar.
3. Komşulara bağlanır; `READY`.
4. Koordinatör komutlarıyla stage çalıştırıcıyı yürütür.
5. Düzenli kalp atışı gönderir. Koordinatör bağlantısı koparsa kendini kapatır (sahipsiz süreç kalmaz).

### 4.9 Checkpoint (`checkpoint`)

- **Ne zaman:** Yalnızca adım sınırında (tüm stage'ler aynı adımda, optimizer adımından sonra).
- **Protokol:** Koordinatör `SAVE k` gönderir → her stage kendi dosyalarını yazar → `SAVED k` → hepsi gelince koordinatör `manifest.json`'u **en son** yazar. Manifest yoksa o checkpoint geçersizdir.
- **Biçim (blok bazlı):**
  ```
  checkpoints/<run_id>/step_000050/
    manifest.json                  # adım, plan, blok listesi, dosya özetleri, veri konumu
    block_0003.safetensors         # blok ağırlıkları
    block_0003.optim.safetensors   # optimizer durumu, parametre ADINA göre (indeksine göre değil)
    stage_1.rng.pt                 # RNG durumları (torch.load weights_only=True ile)
  ```
- **Blok bazlı olmasının nedeni:** Farklı bir bölme planıyla (ör. bir makine eksikse 2 makineye) yeniden yüklenebilir. RNG durumları stage bazlı olduğundan farklı planla devamda yeniden seed'lenir; "kesintisiz eğitimle eşdeğer devam" garantisi yalnızca **aynı planla** devam için geçerlidir.
- **Konum (v1):** Her worker kendi diskine yazar. Aynı makinelerde (veya ortak klasörde, ör. Docker volume) devam doğrudan çalışır; farklı makinelere taşımak elle kopyalama gerektirir (belgelenir). LoRA'da kaydedilecek veri küçük olduğundan merkezileştirme Alt proje 2'de değerlendirilir.

### 4.10 Ölçüm ve kayıt (`metrics`)

- **Olay kaydı:** Her işlem için `{step, mb, kind: F|B|send|recv|optim|wait, stage, t_start, t_end, bytes}`. GPU işlemleri CUDA event'leriyle zamanlanır; CPU'da monotonik saat.
- **Saat hizalama:** Kayıttaki saat farkı tahmini ile tüm olaylar koordinatörün saatine çevrilir.
- **Modlar:** `fast` (yalnızca adım metrikleri) ve `trace` (tüm olaylar; biraz yavaşlatır).
- **Toplama:** Worker'lar olayları belirli aralıklarla toplu halde kontrol katmanı üzerinden koordinatöre gönderir.
- **Sonuç klasörü:**
  ```
  runs/<run_id>/
    config.toml       # kullanılan yapılandırmanın kopyası
    plan.json         # bölme planı
    hardware.json     # worker donanımları, sürümler, git commit
    metrics.jsonl     # adım başına: kayıp, adım süresi, token/sn, ölçülen boşta kalma oranı,
                      #   stage başına hesaplama/bekleme/iletişim süresi, en yüksek bellek, aktarılan bayt
    events/stage_<i>.jsonl
    trace.json        # Chrome Trace formatı → Perfetto'da açılır
  ```

### 4.11 Eşdeğerlik aracı (`verify`)

İki düzeyli garanti:

1. **Pipeline ≡ blokların sıralı zinciri** (bu alt proje): motorun eşdeğerlik testleri bunu garanti eder.
2. **Blokların sıralı zinciri ≡ orijinal model** (K1, Alt proje 3): ajanın ürettiği adaptör için tek süreçte kontrol edilir.

Bu alt projede tek süreçli referans eğitim ve genel bir karşılaştırma yardımcısı yazılır:

```python
def train_reference(spec, batches, *, seed, optimizer, lr,
                    num_microbatches=1, max_grad_norm=None, device="cpu") -> TrainResult
def compare_training(reference: TrainResult, candidate: TrainResult,
                     *, rtol: float | None = None, atol: float | None = None) -> Report
```

`TrainResult`: adım kayıpları, ilk adımdaki tüm gradyanlar (`"<blok>.<parametre adı>"` anahtarıyla) ve son ağırlıklar. `Report`: geçti/kaldı ve farklı çıkan her kaydın listesi. Dropout varsa karşılaştırma dropout kapalı yapılır.

**Karşılaştırmanın iki adımı (planlama sırasında yapılan ölçümle netleşti):**
- **Pipeline ≡ aynı mikro-batch'lerle gradyan biriktiren referans:** Aynı işlemler aynı sırayla yapıldığı için CPU'da **bit bit eşit** (`rtol = atol = 0`).
- **Biriktiren referans ≡ tam batch referansı:** Yalnızca toplama sırası değişir; SGD ile varsayılan toleranslar içinde. AdamW bu testte kullanılmaz: matematiksel olarak sıfır olan gradyanlardaki ~1e-9'luk gürültüyü (ör. attention'ın key bias'ı) büyütür ve ~5e-5'lik farklar üretir. Bu bir hata değil, Adam'ın doğası.
- Global norm kırpma, normu `clip_grad_norm_`'dan farklı sırayla topladığından bit bit değil toleransla karşılaştırılır.

### 4.12 Yapılandırma ve CLI

Yapılandırma TOML'dur (Python 3.11+ standart kütüphanesindeki `tomllib`; ek bağımlılık yok):

```toml
[run]
name = "tiny-gpt-demo"
seed = 42
steps = 200
output_dir = "runs"

[model]
spec = "examples.tiny_gpt.model:spec"
config = { n_layers = 8, d_model = 256, n_heads = 4, vocab = 1024, seq_len = 128 }

[data]
fn = "examples.tiny_gpt.data:batches"

[training]
global_batch = 32
micro_batches = 8
schedule = "1f1b"            # "gpipe" | "1f1b"
optimizer = "adamw"          # "adamw" | "sgd"
lr = 3e-4
max_grad_norm = 1.0          # opsiyonel

[partition]
strategy = "equal_params"    # "equal_params" | "manual"
# boundaries = [0, 4, 7, 10]                        # manual için
# worker_order = ["lab-pc-1", "lab-pc-2", "lab-pc-3"]  # opsiyonel; yoksa kayıt sırası

[cluster]
coordinator = "192.168.1.10:29500"
expected_workers = 3
token_env = "DMODEL_TOKEN"

[checkpoint]
every_steps = 50
dir = "checkpoints"

[metrics]
mode = "fast"                # "fast" | "trace"
```

Komutlar:

| Komut | İş |
|---|---|
| `dmodel coordinator --config run.toml [--resume <checkpoint>]` | Koordinatörü başlatır |
| `dmodel worker [--name ad] --coordinator host:port --listen host:port --device cpu\|cuda:N` | Bir worker başlatır |
| `dmodel launch-local --config run.toml --workers 3` | Aynı bilgisayarda koordinatör + N worker'ı ayrı süreçler olarak 127.0.0.1 üzerinde başlatır (gerçek modla aynı kod yolu) |

---

## 5. Bir eğitim adımında veri akışı

1. Koordinatör `STEP k` gönderir.
2. Stage 0 global batch'i okur, M mikro-batch'e böler.
3. Her stage kendi zamanlama listesini (`gpipe` / `one_f_one_b`) sırayla uygular:
   - `F`: girdi al → blokları çalıştır → çıktıyı (+ etiketleri) sonrakine gönder / son stage'de kaybı hesapla.
   - `B`: gradyanı al → geri yayılım → girdi gradyanını öncekine gönder.
4. Tüm mikro-batch'ler bitince: bağlı ağırlık gradyanları toplanır → (opsiyonel) global norm kırpma → optimizer adımı.
5. Stage'ler `DONE k` gönderir; son stage kaybı ekler.
6. Koordinatör metrikleri yazar; gerekiyorsa checkpoint alır; sonraki adıma geçer.

---

## 6. Hata durumları

İlke: **bir şey bozulursa iş temiz şekilde durur, açık bir hata mesajı verir, son checkpoint'ten devam edilebilir.**

| Durum | Tespit | Tepki |
|---|---|---|
| Worker çöktü / makine kapandı | TCP bağlantısı koptu veya 3 kalp atışı kaçtı | Koordinatör herkese `ABORT` gönderir; kim, hangi adımda, neden düştü raporlanır |
| Stage içinde istisna (exception) | Worker yakalar, traceback'i koordinatöre gönderir | `ABORT`; traceback kullanıcıya gösterilir |
| Beklenen tensör gelmedi | Posta kutusu zaman aşımı (yapılandırılabilir) | Hata koordinatöre bildirilir → `ABORT` |
| Koordinatör çöktü | Worker'lar kontrol bağlantısının koptuğunu görür | Worker'lar kendini kapatır |
| Bellek yetersiz (OOM) | DRY_RUN adımında | Hangi stage'de olduğu + yeniden bölme önerisi ile durur |
| Yanlış token | El sıkışmada HMAC uyuşmazlığı | Bağlantı reddedilir, logda belirtilir |
| Sürüm / kod uyuşmazlığı | Sürüm: kayıtta; kod özeti: worker `assign`'da | Sürümde kayıt reddedilir; kodda eğitim başlamadan durulur; farkın ne olduğu söylenir |
| Komşuya bağlanılamıyor | DEPLOYING sırasında bağlantı hatası | Durur; adres/port ve güvenlik duvarı (firewall) ipucu verir |

Devam: `dmodel coordinator --config run.toml --resume checkpoints/<run_id>/step_000050`.

---

## 7. Proje yapısı

```
distributed_model/
├── pyproject.toml                # Python ≥ 3.11; bağımlılıklar: torch, numpy (tensör baytlarına kopyasız erişim), safetensors (checkpoint aşamasında)
├── src/dmodel/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── spec.py                   # ModelSpec, BlockInfo, meta çıkarma, seed'li inşa
│   ├── partition.py              # PartitionPlan, Partitioner, equal_params, manual
│   ├── schedule.py               # Action, gpipe, one_f_one_b, simulate
│   ├── batching.py               # mikro-batch bölme
│   ├── optim.py                  # optimizer kurulumu (stage'ler ve referans ortak)
│   ├── ties.py                   # bağlı ağırlıklar
│   ├── inprocess.py              # tüm pipeline'ı tek süreçte, stage başına bir thread ile çalıştırma
│   ├── transport/
│   │   ├── base.py               # Transport arayüzü
│   │   ├── framing.py            # mesaj formatı, tensör (de)serileştirme
│   │   ├── auth.py               # HMAC el sıkışma
│   │   ├── mailbox.py
│   │   ├── tcp.py                # TcpTransport + IO thread
│   │   └── memory.py             # MemoryTransport (testler)
│   ├── stage.py                  # StageRuntime
│   ├── worker.py
│   ├── coordinator.py
│   ├── checkpoint.py
│   ├── metrics.py                # olaylar, saat senkronu, trace dışa aktarımı
│   └── verify.py                 # compare_training
├── examples/
│   └── tiny_gpt/                 # model.py, data.py, run.toml
├── tests/
│   ├── unit/
│   ├── equivalence/
│   ├── integration/
│   └── docker/
├── docker/                       # Dockerfile, docker-compose.yml
├── docs/superpowers/specs/
└── .github/workflows/ci.yml
```

---

## 8. Test stratejisi

Geliştirme TDD ile yapılır (testler önce yazılır). Katmanlar hızlıdan yavaşa:

1. **Birim testleri** (ağ yok, saniyeler):
   - `schedule`: her `F(mb)` ilgili `B(mb)`'den önce; tüm stage'lerin listeleri birlikte kilitlenmeden simüle edilebilir; GPipe'ın tepe değeri M, 1F1B'nin tepe değeri ≤ S; boşta kalma oranı formülle uyumlu.
   - `framing`: tüm izinli dtype'lar ve şekiller (0 boyutlu, boş, büyük) için paketle–aç; bozuk başlık, beyaz liste dışı dtype ve aşırı boyut reddedilir.
   - `partition`: `equal_params` dengesi; `manual` doğrulamaları (boşluk, çakışma, boş stage).
   - `auth`: doğru/yanlış token.
   - `mailbox`: zaman aşımı, sıra bağımsızlığı.
2. **Bellek içi simülasyon:** `MemoryTransport` ile birden fazla `StageRuntime` aynı süreçte, soketsiz ve deterministik.
3. **Eşdeğerlik testleri** (çekirdeğin kalbi): `examples/tiny_gpt` küçük ayarlarla; stage sayısı {2, 3, 4} × M {1, 2, 4, 8} × {GPipe, 1F1B}; kayıp + gradyanlar + N adım sonraki ağırlıklar, aynı mikro-batch'lerle biriktiren tek süreçli referansla **bit bit** karşılaştırılır; biriktiren referans da tam batch referansıyla SGD ve toleransla karşılaştırılır (§4.11). Ayrıca: bağlı ağırlık durumu, `max_grad_norm` açık durumu, tuple çıktılar ve tamsayı yolcu tensörler, kullanılmayan çıktılar.
4. **Localhost entegrasyon** (gerçek süreçler, TCP): `launch-local` ile 3 worker; kayıp düşüyor ve eşdeğerlik sağlanıyor. **Hata enjeksiyonu:** adımın ortasında bir worker öldürülür → temiz `ABORT` → checkpoint'ten devam → sonuç kesintisiz çalıştırmayla eşdeğer.
5. **Docker çoklu makine** (elle / ara sıra): 3 Linux konteyneri; `tc netem` ile yapay gecikme ve bant kısıtı (tez deneyi aracı olarak da kullanılır); Windows (yerel) + Linux konteynerleri karışık çalıştırma.
6. **CI (GitHub Actions):** 1–4 her commit'te Linux ve Windows üzerinde CPU ile.

| Başarı kriteri (§1) | Doğrulayan test |
|---|---|
| 1. Eşdeğerlik | Katman 3 |
| 2. Çalışma modları | Katman 4, 5 |
| 3. Hata ve devam | Katman 4 (hata enjeksiyonu) |
| 4. Ölçüm | Katman 4 (sonuç klasörü ve `trace.json` içeriği kontrol edilir) |
| 5. CI | Katman 6 |

---

## 9. Riskler ve önlemler

| Risk | Önlem |
|---|---|
| Python/asyncio ile büyük tensör aktarımında kopyalama yükü | Erken ölçüm (framing benchmark'ı); `memoryview` ile gereksiz kopyalardan kaçınma; darboğaz görülürse optimizasyon ayrı görev olarak ele alınır |
| CUDA işlemlerinin deterministik olmaması | Eşdeğerlik testleri CPU fp32'de; GPU testleri toleranslı |
| Windows asyncio farkları (Proactor döngüsü) | CI'da Windows koşusu; karışık Windows+Linux testi |
| Saat hizalama hatası trace'i bozar | Saat farkı tahmini + tahmini belirsizliğin `hardware.json`'a yazılması |
| Kullanıcı modülünün makineler arasında farklı olması | Kod özeti kontrolü (§4.1) |

---

## 10. Alt proje 2 ve 3 için kancalar

| Kanca | Kullanan |
|---|---|
| `ModelSpec` arayüzü | Alt proje 2'nin HF adaptörleri (kısmi ağırlık yükleme `build_block` içinde yapılır) |
| `tied_parameters()` | GPT-2 gibi bağlı ağırlıklı modeller (Alt proje 2) |
| `Partitioner` arayüzü, `BlockInfo` | K2'nin DP bölücüsü |
| Olay kaydı + `simulate` | K2'nin profiler'ı ve maliyet modeli; tez grafikleri |
| `verify.compare_training` | K1'in doğrulayıcısı |
| `Transport` arayüzü | Tez karşılaştırması için ileride eklenebilecek `torch.distributed` (Gloo) taşıyıcısı |
| Blok bazlı checkpoint | Farklı planla yeniden yükleme; K2 deneyleri |

---

## 11. Sözlük

| Terim | Anlamı |
|---|---|
| Stage | Bir worker'ın sahip olduğu ardışık blok grubu |
| Mikro-batch | Global batch'in pipeline'da akan küçük parçası |
| Boşta kalma oranı (bubble) | Stage'lerin bekleyerek geçirdiği zamanın oranı |
| Senkron pipeline (flush) | Adım sonunda tüm mikro-batch'ler bitmeden güncelleme yapılmaması |
| Kontrol katmanı | Koordinatör ↔ worker küçük JSON mesajları |
| Veri katmanı | Worker ↔ worker tensör aktarımı |
| Checkpoint | Eğitimin devam ettirilebilmesi için alınan kayıt |

---

## 12. Aşama B ile netleşen ayrıntılar (2026-10-16)

- **IO modeli:** Worker'larda bir `IOThread` asyncio döngüsü çalıştırır; koordinatör asyncio'yu ana thread'inde çalıştırır (aşağıdaki proactor yarışı koordinatörde yakalanmaz; yeniden üretilemedi). Windows'ta CPython'un proactor döngüsü, iptal edilen bir IO işleminin aynı anda tamamlanmasında `InvalidStateError` ile döngüden çıkabilir; `IOThread` döngüyü yeniden başlatır.
- **Kimlik doğrulama (karşılıklı):** Her bağlantı `challenge{nonce_s}` → `auth{mac: HMAC(token, "dmodel-client:"+nonce_s), nonce: nonce_c}` → `auth_ok{mac: HMAC(token, "dmodel-server:"+nonce_c)}` ile açılır; böylece worker da karşısındakinin token'ı bildiğini doğrular (token, worker'lara hangi kodun içe aktarılacağını söyleme yetkisi verir). Doğrulamadan önce ve kontrol kanalında yüklü (payload) mesaj kabul edilmez; doğrulamayı geçemeyen her bağlantı (ör. bir HTTP isteği) yalnızca kapatılır, çalıştırmayı etkilemez.
- **`Transport.send`** mesajı dönmeden önce serileştirir; çağıran tensörlerini sonra değiştirebilir.
- **Veri adresi:** Worker varsayılan olarak koordinatöre bağlandığı yerel adresi (`--advertise` ile değiştirilebilir) ve `--listen` portunu ilan eder.
- **Kontrol mesajları:** `register`, `welcome`/`reject`, `assign`, `ready`, `step`, `step_done`, `norm`/`norm_total`, `error`, `shutdown`, `abort` (ayrıntı: Aşama B planı, Task 6).
- **Sürüm uyumu:** Python major.minor, torch temel sürümü (`+cu126`/`+cpu` eki hariç), dmodel sürümü ile dmodel kaynak kodunun parmak izi (`0.1.0+<12 hex>`) ve bayt sırası aynı olmalı; kayıt sırasında kontrol edilir.
- **Kod özeti:** `model.spec` ve `data.fn` modüllerinin ait olduğu en üst paketin bütün `.py` dosyaları üzerinden, satır sonları normalize edilerek hesaplanır (Windows ve Linux kopyaları eşleşir; çok dosyalı modellerde yardımcı modüller de kapsanır). Koordinatör özeti `assign` ile gönderir; worker kendi kopyasıyla karşılaştırır ve farkta eğitim başlamadan çalıştırma durur.
- **Erken kontrol:** Koordinatör dinlemeye başlamadan önce modeli (`meta`), bağlı ağırlıkları, `data.fn`'i ve bölme planını (yer tutucu worker adlarıyla) kontrol eder; hatalı bir yapılandırma hiçbir worker bağlanmadan bildirilir.
- **Kurulu komut:** `dmodel` çalışma klasörünü `sys.path`'e ekler (`python -m dmodel` ile aynı).
- **Yapılandırma eklemeleri:** `training.weight_decay`, `training.lr_schedule` (`constant` | `cosine`), `training.warmup_steps`, `training.recv_timeout`. `[checkpoint]` ve `[metrics]` bölümleri Aşama C'de eklenecek.
- **Sonuç klasörü (B):** `plan.json` ve `metrics.jsonl` (`step`, `loss`, `step_time_s`). Kalan içerik (§4.10) Aşama C'de.
- **Hata tespiti (B):** Worker hatası (`error`) ve bağlantı kopması anında tüm çalıştırmayı durdurur. Eğitim başlamadan ayrılan worker'ın adı ve yeri boşaltılır (yeniden bağlanabilir). Kaybolan makineyi yakalayan kalp atışı Aşama C1'de (§13); asılı ama bağlı worker için bkz. §13.
- **Loopback kuralı:** Bir kısmı loopback (`127.0.0.1`/`localhost`), bir kısmı LAN adresi ilan eden worker'larla çalıştırma eğitimden önce durdurulur ve `--advertise` önerilir.
- **Docker:** Temel Compose kurulumu (koordinatör + 3 worker) Aşama B'de. `tc netem` ile ağ koşulu taklidi Aşama C'de.
- **Gözlem (ölçüm):** Aynı yapılandırmayla Windows'ta 3 süreçli `launch-local` (1 thread) ile Docker'daki 3 Linux konteyneri (2 thread) 30 adımda neredeyse aynı kayıp eğrisini verdi: 7/30 adımda bit bit aynı, en büyük fark 1.2e-7 (float32 yuvarlaması) ve fark büyümedi. Bit bit eşitlik garantisi yalnızca aynı platform ve aynı thread sayısı için geçerlidir.

---

## 13. Aşama C1 ile netleşen ayrıntılar (2026-10-16)

- **Deneme adımı (§4.7):** `READY`'den sonra koordinatör `dry_run` gönderir; her stage adım numarası `-1` ile, öğrenme oranı 0 iken tam bir adım atar, ardından optimizer ve zamanlayıcı durumunu, tamponları (ör. BatchNorm istatistikleri), RNG'yi ve gradyanları geri yükler; `dry_run_done{peak_memory_bytes}` ile CUDA tepe belleğini bildirir. Bellek yetersizliği "stage S ran out of memory during the dry run …" ve öneriyle bildirilir. Stage 0 deneme için ayrı bir veri yineleyicisi kullanır; eğitim yine ilk batch'ten başlar.
- **Kalp atışı (§6):** `cluster.heartbeat_timeout` (varsayılan 10 sn); worker'ın IO thread'i `timeout/4` aralıkla `heartbeat` gönderir (hesaplama sürerken de). Koordinatör bu süre boyunca hiçbir şey duymadığı worker'ı kayıp sayar: eğitim sırasında çalıştırma durur, eğitimden önce ad ve yer boşaltılır. Kalp atışı sürecin ve makinenin canlı olduğunu gösterir, hesaplamanın ilerlediğini değil: adım içinde takılan bir stage'i çok stage'li çalıştırmada komşuların `training.recv_timeout`'u yakalar; deneme adımı, checkpoint yükleme/kaydetme sırasında veya tek worker'lı çalıştırmada takılan (ama yaşayan) bir worker için süre sınırı yoktur, kullanıcı Ctrl-C ile durdurur. (Sabit bir süre sınırı büyük modelde uzun süren meşru deneme adımı veya kaydı yanlışlıkla durdurabilir.) Worker kayıttan önce bir kez `torch.cuda.is_available()` çağırır: NVIDIA sürücülü makinede bu ilk çağrı GIL'i ~1 sn tutar ve PyTorch'un optimizer adımı onu CPU'da da yapar; kalp atışları başladıktan sonra olsaydı kısa zaman aşımında canlı worker ölü sanılırdı.
- **Checkpoint (§4.9):** Kontrol mesajları `save`/`saved`, `load`/`loaded`. Blok başına `block_<i>.safetensors` (ağırlık + tampon) ve `block_<i>.optim.safetensors` (optimizer durumu, `"<param>::<anahtar>"`); stage başına `stage_<s>.rng.safetensors` (pickle yerine safetensors). Zamanlayıcı durumu (JSON) manifestte. Manifest en son ve atomik (`.tmp` + `os.replace`) yazılır. Devam: aynı model ve blok sayısı, `completed_steps < run.steps` şartı; farklı planla da yüklenir; RNG yalnızca stage aynı blokları tutuyorsa geri yüklenir (CPU üreteci ve CUDA stage'inde yalnızca o cihazın üreteci; CPU stage'i CUDA'ya dokunmaz, daha az GPU'lu makinede de yüklenir); stage 0 veri akışında tamamlanan adım kadar batch atlar. Aynı makinelerde devam ederken (`worker_order` yoksa) her worker kayıt sırası ne olursa olsun kaydettiği stage'i geri alır, çünkü blokları kendi diskindedir; başka makinelerde veya farklı sayıda worker'la devam için klasörler birleştirilip her makinede aynı yola konur. Yollar worker'lara `/` ile gönderilir (Windows koordinatörü + Linux worker'ları). Ölçüm: Linux konteynerlerinde kaydedilen checkpoint Windows'ta `launch-local` ile sürdürüldü.
- **Kimlik doğrulama öncesi sınırlar:** Başlık en fazla 4096 bayt; aynı anda en fazla 32 doğrulanmamış bağlantı.
- **GPU:** GPU'lu worker'larda PyTorch'un "no current CUDA context" uyarısı susturulur (autograd'ın CUDA thread'indeki ilk işlem cuBLAS olduğunda çıkan zararsız uyarı). Ölçüm: 3 worker aynı GPU'yu paylaşarak eğitildi; GPU'da kaydedilen checkpoint GPU'da bit bit aynı, CPU'da ≤1.2e-7 farkla sürdürüldü; CPU checkpoint'i GPU'da ≤2.4e-7 farkla sürdürüldü.
- **Küçük düzeltmeler:** Sonuç klasörü adları çakışmaz (`-2`, `-3` eki); veri bitince açık mesaj; `launch-local --workers` en az 1; dolu port/yanlış host traceback'siz bildirilir; Docker'da `init: true` (durdurma ~1.7 sn) ve `checkpoints/` bağlaması; thread istisnaları pytest'te (CI dahil) hata.
