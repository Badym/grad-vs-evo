# Jak to działa: metody, trening i wyniki

Dokument do nauki. Tłumaczy prostym językiem każdą metodę z tego projektu: jaki jest pomysł, co dokładnie dzieje się krok po kroku, jak przebiega trening i co wyszło. Na końcu jest ściąga, pytania na obronę z odpowiedziami i słowniczek.

## Spis treści

**Część I. Podstawy**
1. [Całość w jednej minucie](#1-całość-w-jednej-minucie)
2. [Czym jest sieć i co znaczy, że się uczy](#2-czym-jest-sieć-i-co-znaczy-że-się-uczy)

**Część II. Metody**

3. [Gradient: SGD i Adam](#3-gradient-sgd-i-adam)
4. [Algorytm genetyczny](#4-algorytm-genetyczny)
5. [Strategia ewolucyjna](#5-strategia-ewolucyjna)
6. [NEAT: ewolucja, która buduje sieć](#6-neat-ewolucja-która-buduje-sieć)
7. [Gradient bez klucza odpowiedzi: REINFORCE i PPO](#7-gradient-bez-klucza-odpowiedzi-reinforce-i-ppo)
8. [Metody dodatkowe: gradient zastępczy, nagroda za nowość, losowanie](#8-metody-dodatkowe)
9. [Wszystkie metody obok siebie](#9-wszystkie-metody-obok-siebie)

**Część III. Trening i wyniki**

10. [Jak dokładnie wygląda jeden eksperyment](#10-jak-dokładnie-wygląda-jeden-eksperyment)
11. [Skąd wiadomo, że różnica jest prawdziwa](#11-skąd-wiadomo-że-różnica-jest-prawdziwa)
12. [Co pokazał każdy eksperyment](#12-co-pokazał-każdy-eksperyment)
13. [Odpowiedź na pytanie z tematu pracy](#13-odpowiedź-na-pytanie-z-tematu-pracy)

**Część IV. Do nauki**

14. [Ściąga](#14-ściąga)
15. [Pytania na obronę](#15-pytania-na-obronę)
16. [O czym łatwo powiedzieć źle](#16-o-czym-łatwo-powiedzieć-źle)
17. [Sprawdź się](#17-sprawdź-się)
18. [Słowniczek](#18-słowniczek)
19. [Źródła](#19-źródła)

**Jak czytać.** Za pierwszym razem przeczytaj rozdziały 1–5, 10 i 13. To wystarczy, żeby rozumieć całą pracę. Potem dołóż resztę metod (6–8) i wyniki (12). Na koniec przejdź przez pytania (15) i sprawdź się (17).

---

# Część I. Podstawy

## 1. Całość w jednej minucie

Sieć neuronowa to maszynka z mnóstwem pokręteł. Pokrętła nazywają się **wagami**. Zależnie od ich ustawienia ta sama sieć rozpoznaje cyfry, prowadzi autko albo robi głupoty.

**Uczenie to szukanie dobrego ustawienia pokręteł.** W tej pracy porównujemy dwa sposoby szukania:

| | Gradient | Ewolucja |
|---|---|---|
| Porównanie | jeden uczeń z korepetytorem, który przy każdym zadaniu mówi, co poprawić | pięćdziesięciu uczniów bez korepetytora, którym mówi się tylko, kto wypadł najlepiej |
| Ile sieci naraz | jedna | cała grupa, tu 50 |
| Skąd wie, co zmienić | liczy, w którą stronę przekręcić **każde** pokrętło | próbuje losowych zmian i zostawia te, które pomogły |
| Czego potrzebuje | musi znać wnętrze sieci i umieć policzyć pochodne | wystarczy ocena: jedna liczba na sieć |
| Typowe metody | SGD, Adam, PPO | algorytm genetyczny, strategia ewolucyjna, NEAT |

**Najważniejszy wynik projektu:** na łatwych zadaniach oba sposoby dochodzą do podobnej jakości, ale gradient potrzebuje dużo mniej prób. Na trudnych wygrywa też jakością. Ewolucja ma przewagę tam, gdzie gradientu nie da się policzyć albo gdzie nie ma się czego złapać.

## 2. Czym jest sieć i co znaczy, że się uczy

### 2.1. Jeden neuron

Neuron robi trzy rzeczy:

1. mnoży każde wejście przez jego wagę,
2. sumuje to i dodaje jeszcze jedną liczbę, **bias** (przesunięcie),
3. przepuszcza wynik przez **funkcję aktywacji**, u nas `tanh`.

```
wyjście = tanh(waga1 · wejście1 + waga2 · wejście2 + bias)
```

`tanh` ściska dowolną liczbę do przedziału od -1 do 1. Działa jak ściemniacz światła: mała zmiana na wejściu daje małą zmianę na wyjściu.

**Po co aktywacja?** Bez niej cała sieć, nawet bardzo głęboka, umiałaby narysować tylko prostą linię. Dzięki niej granica może się wyginać. XOR i dwóch księżyców prostą linią rozdzielić się nie da.

### 2.2. Cała sieć na przykładzie XOR

XOR to pytanie „czy dwie liczby są różne?”:

| Wejście 1 | Wejście 2 | Poprawna odpowiedź |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Nasza sieć ma 2 wejścia, 4 neurony ukryte i 1 wyjście. Ile ma pokręteł?

```
wejścia -> ukryte:   2 · 4 wag + 4 biasy = 12
ukryte  -> wyjście:  4 · 1 wag + 1 bias  =  5
razem                                      17
```

Tak samo liczy się każdą inną sieć. Bazgroły mają 784 wejścia (obrazek 28 na 28), warstwy po 64 i 32 neurony i 10 wyjść, a to daje 52 650 wag.

W kodzie wszystkie wagi sieci to **jeden długi rząd liczb** ([src/siec.py](../src/siec.py)). Dzięki temu gradient i ewolucja pracują na dokładnie tej samej sieci. Dla ewolucji taki rząd liczb to po prostu „geny”.

### 2.3. Co sieć odpowiada

- **Pytania tak/nie** (XOR, księżyce): sieć daje jedną liczbę, którą zamieniamy na procent pewności od 0 do 1. Powyżej 0,5 znaczy „tak”.
- **Wybór jednej z kilku rzeczy** (Iris, cyfry, bazgroły): sieć daje tyle liczb, ile jest możliwości. Zamieniamy je na procenty, które sumują się do 100%, i wygrywa największy.
- **Sterowanie** (autko, robot): liczby to od razu ruchy, np. skręt i gaz.

### 2.4. Błąd, czyli jedna liczba mówiąca, jak bardzo jest źle

Sama trafność („ile odpowiedzi dobrych”) jest za zgrubna, bo nie mówi, czy sieć była pewna. Dlatego w zadaniach z kluczem odpowiedzi liczymy **entropię krzyżową**. Patrzy na to, ile procent pewności sieć dała poprawnej odpowiedzi:

| Pewność poprawnej odpowiedzi | Błąd |
|---|---|
| 99% | 0,01 |
| 50% (rzut monetą) | 0,69 |
| 10% | 2,30 |
| 1% (pewna siebie i w błędzie) | 4,61 |

Dwie ważne cechy:

- za **pewną siebie pomyłkę** kara jest ogromna,
- nawet gdy odpowiedź jest już dobra, błąd może dalej maleć, bo sieć staje się pewniejsza. Dlatego niższy błąd nie zawsze znaczy lepszą trafność.

Błąd całej sieci to średnia ze wszystkich przykładów. **Uczenie to szukanie wag, przy których ta średnia jest jak najmniejsza.** Robią to wszystkie metody, różnią się tylko sposobem szukania.

W autku, labiryncie i u robota nie ma poprawnych odpowiedzi. Zamiast błędu są tam **punkty**, na przykład za przejechaną drogę.

### 2.5. Górski krajobraz

Wyobraź sobie teren, w którym każde miejsce to jedno ustawienie wag, a wysokość to błąd. Uczenie to szukanie najniższej doliny we mgle.

- **Gradient** czuje stopą, w którą stronę teren opada, i schodzi krok po kroku.
- **Ewolucja** zrzuca 50 zwiadowców, pyta każdego tylko o wysokość i następnych wysyła w okolice najlepszych.

Prawdziwy teren nie ma dwóch wymiarów, tylko tyle, ile jest wag: w bazgrołach 52 650. To dlatego podpowiedź „w którą stronę” jest tyle warta.

### 2.6. Trzy porcje danych

| Część | Do czego służy | Porównanie |
|---|---|---|
| **Nauka** (60%) | na niej metody poprawiają wagi | zadania domowe |
| **Walidacja** (20%) | podpowiada, kiedy przestać i jakie ustawienia wybrać | próbny egzamin |
| **Test** (20%) | sprawdza wynik, nie wpływa na żadną decyzję | prawdziwy egzamin |

To podział dla Iris, Wine, Breast Cancer, cyfr i bazgrołów. Punkty w księżycach losuje program: 200 do nauki, 200 do walidacji i 1000 do testu.

**Przeuczenie** to kucie na pamięć: błąd na danych do nauki dalej spada, a na nowych rośnie. Walidacja przed tym chroni. Do testu nie idzie ostatnia sieć, tylko ta, która najlepiej wypadła na próbnym egzaminie.

### 2.7. Ewaluacja i budżet, czyli jak porównywać uczciwie

**Jedna ewaluacja = jedna sieć raz rozwiązuje całą porcję danych do nauki.** To wspólna waluta wszystkich metod. Każda dostaje taki sam budżet, na przykład 5000 ewaluacji.

Zobacz, co z tego wynika:

| | Co robi za 5000 ewaluacji |
|---|---|
| Gradient | poprawia jedną sieć **5000 razy** |
| Algorytm genetyczny | ma 50 sieci, więc starcza mu na **100 pokoleń** |
| Strategia ewolucyjna | ma 50 kopii, więc przesuwa sieć **100 razy** |

Liczenie samych ewaluacji nie jest idealne, bo ewaluacja gradientu to przejście w przód i jeszcze przejście wstecz. W bazgrołach kosztuje ok. 1,8 raza więcej czasu. Dlatego obok zawsze podajemy też sekundy.

---

# Część II. Metody

## 3. Gradient: SGD i Adam

Kod: [src/metody/gradient.py](../src/metody/gradient.py)

### 3.1. Pomysł

Dla każdej wagi liczymy jedną rzecz: **co stanie się z błędem, jeśli tę wagę odrobinę zwiększę?** Ta liczba to gradient tej wagi.

- gradient dodatni: zwiększanie szkodzi, więc wagę zmniejszamy,
- gradient ujemny: zwiększanie pomaga, więc wagę zwiększamy,
- gradient bliski zera: ta waga teraz nic nie zmienia.

Stąd cała metoda w jednej linijce:

```
nowa waga = stara waga - krok · gradient
```

### 3.2. Przykład z jedną wagą

Sieć ma jedną wagę `w`, a jej odpowiedź to `w · 2`. Poprawna odpowiedź to 6, więc szukamy `w = 3`. Błąd liczymy jako (odpowiedź - 6)². Startujemy od `w = 1`, krok to 0,05.

| Krok nauki | Waga | Odpowiedź | Błąd | Gradient |
|---|---|---|---|---|
| start | 1,000 | 2,00 | 16,00 | -16,00 |
| 1 | 1,800 | 3,60 | 5,76 | -9,60 |
| 2 | 2,280 | 4,56 | 2,07 | -5,76 |
| 3 | 2,568 | 5,14 | 0,75 | -3,46 |
| 4 | 2,741 | 5,48 | 0,27 | -2,07 |
| 5 | 2,844 | 5,69 | 0,10 | -1,24 |

Pierwszy ruch: `1 - 0,05 · (-16) = 1,8`. Im bliżej celu, tym łagodniejszy teren, więc kroki same maleją.

**A co, gdy krok jest za duży?** Ten sam przykład z krokiem 0,3:

| Krok nauki | Waga | Błąd |
|---|---|---|
| start | 1,0 | 16 |
| 1 | 5,8 | 31 |
| 2 | -0,9 | 61 |
| 3 | 8,5 | 120 |

Metoda przeskakuje dolinę na drugą stronę, coraz wyżej. **Dlatego krok uczenia to najważniejsze ustawienie gradientu.** Dokładnie to, tylko w większej skali, zepsuło gradient u chodzącego robota (E10).

### 3.3. Propagacja wsteczna: skąd gradient dla wszystkich wag naraz

Można by poruszać każdą wagą po kolei i patrzeć, co się stanie z błędem. Przy 52 650 wagach trzeba by na jeden krok nauki 52 650 prób. **Propagacja wsteczna** daje to samo po jednym przejściu w przód i jednym wstecz.

Pomysł: błąd jest na końcu sieci, więc odpowiedzialnością za niego dzielimy się od końca do początku. Korzystamy z reguły łańcuchowej: jeśli A wpływa na B, a B na C, to wpływ A na C to iloczyn obu wpływów.

Przykład z siecią, która ma jedno wejście, jeden neuron ukryty i jedno wyjście. Wejście to 1, poprawna odpowiedź to 1, wagi to `w1 = 0,5` i `w2 = 0,8`.

**W przód:**

```
ukryty    = tanh(0,5 · 1)      = 0,462
odpowiedź = 0,8 · 0,462        = 0,370
błąd      = (0,370 - 1)²       = 0,397
```

**Wstecz:**

```
wpływ odpowiedzi na błąd = 2 · (0,370 - 1)                = -1,261
gradient w2 = -1,261 · ukryty = -1,261 · 0,462            = -0,583
gradient w1 = -1,261 · w2 · (1 - ukryty²) · wejście
            = -1,261 · 0,8 · 0,786 · 1                    = -0,793
```

`(1 - ukryty²)` to stromość funkcji `tanh` w tym miejscu. Oba gradienty są ujemne, więc obie wagi trzeba zwiększyć. Po jednym kroku wielkości 0,5 odpowiedź rośnie z 0,37 do 0,78, a błąd spada z 0,397 do 0,048.

W programie robi to jedna linijka, `blad.backward()`. Pod spodem jest właśnie ten rachunek, tylko dla wszystkich wag naraz.

### 3.4. SGD

SGD (*stochastic gradient descent*) to dokładnie wzór z punktu 3.1: krok prosto w dół, zawsze według tej samej zasady.

**Ważny szczegół.** Zwykle SGD uczy się na losowych paczkach danych i stąd słowo „stochastic”. U nas liczy błąd na **wszystkich** danych do nauki naraz, bez paczek. Zrobiliśmy tak, żeby jedna ewaluacja znaczyła to samo w każdej metodzie. Ściśle mówiąc, jest to więc zwykły spadek gradientowy.

### 3.5. Adam

Adam poprawia dwie wady SGD.

1. **Pamięta kierunek (rozpęd).** Zamiast patrzeć tylko na ostatni gradient, bierze średnią z ostatnich. Pojedyncze szarpnięcia się znoszą, a stały kierunek się wzmacnia. Jak kula, która toczy się w dół.
2. **Każda waga ma własną długość kroku.** Adam pamięta, jak duże gradienty zwykle ma dana waga, i dzieli przez tę wielkość. Wagi z małymi gradientami też się więc ruszają, a te z ogromnymi nie wariują.

```
krok wagi ≈ krok uczenia · (średni gradient) / (typowa wielkość gradientu)
```

Widać to na przykładzie z jedną wagą. Gradient wynosi -16, potem -15,2, potem -14,4, a waga rośnie po prostu o ok. 0,1 za każdym razem: 1,0 → 1,1 → 1,2 → 1,3. Liczy się głównie kierunek, a o długości decyduje krok uczenia.

### 3.6. Trening gradientem krok po kroku

```mermaid
flowchart LR
    A["Losowe wagi"] --> B["W przód: odpowiedzi na wszystkie przykłady"]
    B --> C["Błąd: jedna liczba"]
    C --> D["Wstecz: gradient każdej wagi"]
    D --> E["Popraw wszystkie wagi"]
    E --> B
```

Tak wyglądała prawdziwa nauka XOR metodą Adam (powtórzenie nr 1). Cztery liczby to pewność odpowiedzi „1” dla wejść 00, 01, 10 i 11. Poprawnie byłoby 0, 1, 1, 0.

| Ewaluacje | Błąd | Odpowiedzi |
|---|---|---|
| 1 | 0,710 | 0,50 / 0,64 / 0,42 / 0,57 |
| 10 | 0,669 | 0,45 / 0,52 / 0,48 / 0,50 |
| 50 | 0,010 | 0,00 / 0,99 / 0,99 / 0,02 |
| 100 | 0,001 | 0,00 / 1,00 / 1,00 / 0,00 |

Na starcie sieć zgaduje, a po 50 poprawkach zna odpowiedź.

### 3.7. Słabe strony gradientu

**Może utknąć.** W powtórzeniu nr 0 Adam startował z innych losowych wag i skończył tak:

| Ewaluacje | Błąd | Odpowiedzi |
|---|---|---|
| 50 | 0,351 | 0,00 / 1,00 / 0,51 / 0,51 |
| 5000 | 0,347 | 0,00 / 1,00 / 0,50 / 0,50 |

Dwie odpowiedzi są świetne, a w dwóch sieć rzuca monetą. Przez następne prawie 5000 prób nic się nie zmieniło. To **minimum lokalne**: dolinka, z której każdy mały krok prowadzi pod górę, choć obok jest głębsza dolina. Z tych samych wag startowych SGD wyszedł z tej dolinki przed 200. ewaluacją. Adam rozwiązał XOR w 19 z 20 powtórzeń i to jest właśnie to jedno nieudane.

**Potrzebuje pochyłego terenu.** Gdy funkcja jest płaska jak schody, gradient wszędzie wynosi zero i nie wiadomo, dokąd iść. O tym jest E5.

**Potrzebuje znać wnętrze sieci.** Jeśli mamy tylko „czarną skrzynkę”, która zwraca wynik, propagacji wstecznej nie da się zrobić.

**Łatwo się przeucza**, bo szybko schodzi bardzo nisko na danych do nauki.

## 4. Algorytm genetyczny

Kod: [src/metody/genetyczny.py](../src/metody/genetyczny.py). W wynikach nazywa się też „zwykłą ewolucją” albo GA.

### 4.1. Pomysł

Zamiast jednej sieci mamy **populację**: 50 sieci. Każda dostaje ocenę. Lepsze częściej zostają rodzicami, dzieci dostają mieszankę wag rodziców z drobnymi losowymi zmianami i tak w kółko. Nikt nie wie, **dlaczego** jakaś sieć jest lepsza. Wystarczy, że jest.

| W przyrodzie | W programie |
|---|---|
| osobnik | jedna sieć |
| geny | rząd jej wag |
| przystosowanie | błąd: im mniejszy, tym lepiej |
| pokolenie | jedna runda: ocena i tworzenie następnych 50 sieci |

### 4.2. Jedno pokolenie krok po kroku

```mermaid
flowchart LR
    A["50 losowych sieci"] --> B["1. Ocena"]
    B --> C["2. Selekcja: turnieje"]
    C --> D["3. Krzyżowanie"]
    D --> E["4. Mutacja"]
    B --> F["5. Elita: 2 najlepsze bez zmian"]
    E --> G["Następne 50 sieci"]
    F --> G
    G --> B
```

**1. Ocena.** Każda z 50 sieci rozwiązuje całe zadanie i dostaje jedną liczbę, swój błąd. To kosztuje 50 ewaluacji.

**2. Selekcja przez turniej.** Losujemy 3 sieci i ta z najmniejszym błędem zostaje rodzicem. Powtarzamy to 96 razy, bo potrzeba 48 par. Najlepsza sieć trafia do turnieju średnio 5–6 razy na pokolenie, a słabe prawie zawsze przegrywają. Turniej daje jednak szansę także średnim, dzięki czemu populacja nie robi się od razu jednakowa.

**3. Krzyżowanie.** Dziecko bierze każdą wagę losowo od mamy albo od taty, po 50% szans.

**4. Mutacja.** Do **każdej** wagi dziecka dodajemy małą losową liczbę. Jak dużą, mówi **siła mutacji**.

```
mama      [ 0,50  -1,20   0,80   0,10 ]
tata      [ 0,90   0,30  -0,40   0,70 ]
od kogo      M      T      T      M
dziecko   [ 0,50   0,30  -0,40   0,10 ]
mutacja   [+0,08  -0,03  +0,11  -0,06 ]
gotowe    [ 0,58   0,27  -0,29   0,04 ]
```

**5. Elita.** Dwie najlepsze sieci przechodzą dalej bez żadnych zmian. Dzięki temu dobry wynik nie ginie przez pechową mutację. 2 z elity i 48 dzieci to znowu 50.

### 4.3. Prawdziwa nauka XOR

Powtórzenie nr 0, to samo, w którym Adam utknął:

| Ewaluacje | Pokolenie | Błąd najlepszej sieci | Odpowiedzi |
|---|---|---|---|
| 50 | 1 | 0,678 | 0,50 / 0,50 / 0,58 / 0,54 |
| 200 | 4 | 0,584 | 0,29 / 0,88 / 0,22 / 0,28 |
| 400 | 8 | 0,501 | 0,51 / 0,90 / 0,91 / 0,66 |
| 1000 | 20 | 0,165 | 0,01 / 0,52 / 1,00 / 0,01 |
| 5000 | 100 | 0,000 | 0,00 / 1,00 / 1,00 / 0,00 |

Nauka jest wolniejsza i idzie skokami: długo nic, a potem jakieś dziecko trafia na coś lepszego. Na wykresie widać wtedy schodki. Za to utknąć jest trudniej, bo sieci szukają w wielu miejscach naraz.

### 4.4. Siła mutacji

To odpowiednik kroku uczenia i najważniejsze ustawienie tej metody:

- **za mała:** dzieci są prawie takie same jak rodzice i nauka się wlecze,
- **za duża:** dzieci gubią to, co rodzice już umieli.

Małe zadania lubią duże mutacje (XOR: 1,0), a duże sieci delikatne (bazgroły: 0,01). Powód jest prosty: gdy zmieniasz naraz 50 tysięcy wag, nawet małe zmiany razem robią dużą różnicę.

### 4.5. Mocne i słabe strony

| Mocne | Słabe |
|---|---|
| nie potrzebuje gradientu ani wiedzy o wnętrzu sieci | dostaje mało informacji: jedną liczbę na sieć |
| szuka w wielu miejscach, trudniej o utknięcie | w dużych sieciach losowe zmiany rzadko trafiają |
| wystarczy, że jedna sieć na 50 się uda (patrz autko) | mieszanie wag dwóch różnych sieci często psuje obie |
| łatwo podzielić pracę między rdzenie procesora | mutacje dokładają zmiany także do niepotrzebnych wag |

## 5. Strategia ewolucyjna

Kod: [src/metody/strategia.py](../src/metody/strategia.py). To wersja z pracy Salimansa i in. (2017), w skrócie ES.

### 5.1. Pomysł

Tu nie ma 50 różnych uczniów. Jest **jeden uczeń i 50 jego lekko zmienionych kopii**. Uczeń, czyli „środek”, przesuwa się w stronę kopii, którym poszło lepiej, i odsuwa od tych, którym poszło gorzej.

To jak szukanie drogi w dół w zupełnej ciemności: stukasz laską dookoła siebie, zapamiętujesz, gdzie było niżej, i robisz krok w tę stronę.

### 5.2. Jedno pokolenie krok po kroku

1. **Kopie w parach.** Losujemy 25 zmian. Każdej używamy dwa razy: raz dodając ją do środka, raz odejmując. Zmiany są małe: szum 0,05, a w autku i labiryncie 0,2.
2. **Ocena.** Każda z 50 kopii rozwiązuje zadanie (50 ewaluacji).
3. **Ranking.** Nie liczy się dokładny błąd, tylko miejsce: najlepsza dostaje -0,5, najgorsza +0,5, reszta po równo pomiędzy. Dzięki temu jedna kopia z kosmicznym błędem nie przekrzyczy wszystkich.
4. **Kierunek.** Średnia wszystkich zmian, ważona miejscami, pokazuje, gdzie błąd rośnie. Idziemy odwrotnie.
5. **Przesunięcie.** Środek robi krok. Długość kroku wygładza Adam.

### 5.3. Przykład z jedną wagą

To samo zadanie co w punkcie 3.2: odpowiedź to `w · 2`, cel to 6, więc szukamy 3. Środek to 1, szum to 0,1, a kopie są cztery (dwie pary).

| Zmiana | Waga kopii | Błąd | Miejsce |
|---|---|---|---|
| +0,5 | 1,05 | 15,21 | -0,17 |
| -1,2 | 0,88 | 17,98 | +0,50 (najgorsza) |
| -0,5 | 0,95 | 16,81 | +0,17 |
| +1,2 | 1,12 | 14,14 | -0,50 (najlepsza) |

```
kierunek = (-0,17 · 0,5  +  0,5 · (-1,2)  +  0,17 · (-0,5)  +  (-0,5) · 1,2) / (4 · 0,1) = -3,4
```

Wynik jest ujemny, czyli błąd maleje, gdy waga rośnie. Trzeba ją więc zwiększyć, i to się zgadza, bo szukamy 3. **Metoda odgadła właściwą stronę, choć nikt nie policzył pochodnej.** Znała tylko cztery błędy.

### 5.4. To prawie gradient, ale nie gradient

Strategia ewolucyjna **zgaduje kierunek na podstawie prób**, a propagacja wsteczna **liczy go dokładnie**. Stąd:

- ES jest dużo lepsza od algorytmu genetycznego, bo wyciąga wnioski ze wszystkich 50 kopii, a nie tylko z najlepszych,
- ES jest wolniejsza od gradientu, bo jej kierunek jest tylko przybliżony. 50 prób to mało, żeby dobrze zgadnąć kierunek w 50 tysiącach wymiarów.

**Częste pytanie: skoro w środku jest Adam, to czy to nie oszustwo?** Nie. Adam dostaje tu kierunek odgadnięty z rankingu, a nie gradient sieci. Służy tylko do wygładzania kolejnych kroków. Nigdzie nie ma propagacji wstecznej, dlatego metoda działa także na sieci z włącznikami (E5).

### 5.5. Czym różni się od algorytmu genetycznego

| | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|
| Co przechodzi dalej | 50 różnych sieci | jedna sieć, środek |
| Co robi z ocenami | wybiera rodziców | liczy z nich kierunek |
| Krzyżowanie | tak | nie |
| Gdy uda się tylko jednej sieci na 50 | świetnie, zostanie rodzicem | słabo, bo jeden głos ginie w średniej |
| Gdy teren jest gładki i duży | słabo | dobrze |

Ostatnie dwa wiersze tłumaczą dużą część wyników. W autku z punktami tylko za metę lepszy był algorytm genetyczny (96% do 32%), a na cyfrach i bazgrołach strategia.

## 6. NEAT: ewolucja, która buduje sieć

Kod: [src/metody/neat.py](../src/metody/neat.py) i [src/siec_neat.py](../src/siec_neat.py). Napisany od zera według pracy Stanleya i Miikkulainena (2002).

### 6.1. Pomysł

W pozostałych metodach to człowiek ustala, ile sieć ma neuronów. NEAT szuka **jednocześnie wag i budowy sieci**. Ma trzy pomysły.

**1. Zacznij od najprostszej sieci.** Na starcie wejścia są połączone wprost z wyjściami i nie ma żadnych neuronów ukrytych. Neurony i połączenia dochodzą tylko wtedy, gdy się opłacają. Dla XOR to 3 wagi zamiast 17.

**2. Znaczniki połączeń.** Jak skrzyżować dwie sieci o różnej budowie? Każde połączenie ma stały znacznik, u nas parę „skąd, dokąd”. Połączenia o tym samym znaczniku można ze sobą porównać i wymienić. Dziecko bierze budowę lepszego rodzica, a wagi wspólnych połączeń losowo od obojga.

**3. Gatunki.** Nowy neuron zwykle na początku pogarsza wynik, bo jego wagi nie są jeszcze dopasowane. Gdyby taka sieć od razu konkurowała ze wszystkimi, zaraz by zginęła. Dlatego podobne sieci tworzą gatunek i konkurują głównie między sobą. Nowość dostaje czas, żeby się dopracować.

### 6.2. Mutacje

| Co się dzieje | Jak często |
|---|---|
| zmiana wag | u 80% dzieci |
| nowy neuron | u 3% dzieci |
| nowe połączenie | u 5% dzieci |

Nowy neuron staje **w środku istniejącego połączenia**. Pierwsza połowa dostaje wagę 1, druga starą wagę, a stare połączenie się wyłącza. Dzięki temu sieć tuż po zmianie działa prawie tak samo jak przed nią.

```
przed:   A ───0,7──► B
po:      A ──1,0──► N ──0,7──► B
```

### 6.3. Jedno pokolenie

1. Ocena 50 sieci.
2. Podział na gatunki według podobieństwa budowy i wag.
3. Im wyższa **średnia** ocena gatunku, tym więcej miejsc dostaje on w następnym pokoleniu. Duży gatunek nie może więc zagłuszyć małych.
4. Rodzicami jest najlepsze 20% gatunku. Krzyżowanie i mutacja odbywają się w jego obrębie.
5. Gatunek, który przez 15 pokoleń się nie poprawił, ginie. Najlepsza sieć zawsze przechodzi dalej.

### 6.4. Co wyszło

![Sieci, które zbudował NEAT](../porownania/e2_neat/sieci.png)

- Na 4 zadaniach z 6 sieć jest **2–4 razy mniejsza** niż ręczna i podobnie trafna.
- **Parzystości nie rozwiązał ani razu** na 20 prób.
- Na Wine i Breast Cancer prawie nic nie dobudował: sieć jest mała, bo od małej zaczynał. O tym trzeba mówić uczciwie.

## 7. Gradient bez klucza odpowiedzi: REINFORCE i PPO

### 7.1. Na czym polega problem

Przy cyfrach wiadomo, że poprawna odpowiedź to „7”. Autku nikt nie powie „tu trzeba było skręcić o 10 stopni w lewo”. Wiadomo tylko, ile punktów dała cała jazda. To **uczenie ze wzmocnieniem**.

Ewolucji to nie przeszkadza. Ona i tak patrzy tylko na wynik końcowy, więc działa **bez żadnych zmian**. Gradient potrzebuje sztuczki, bo nie ma błędu, który mógłby cofnąć przez sieć.

### 7.2. REINFORCE

Kod: [src/metody/reinforce.py](../src/metody/reinforce.py). Używany w autku i labiryncie.

**Pomysł:** próbuj trochę losowo, a potem rób częściej to, po czym było lepiej niż zwykle.

1. **Jazdy próbne.** Ta sama sieć przejeżdża wszystkie tory 10 razy, a do jej ruchów dodajemy losowe drgania. Raz skręci mocniej, raz słabiej.
2. **Punkty po ruchu.** Dla każdego ruchu liczymy, ile punktów przyszło **od tej chwili do końca jazdy**. Tego, co było wcześniej, ruch nie mógł zmienić.
3. **Przewaga.** Odejmujemy średnią z tej samej chwili. Zostaje odpowiedź na pytanie: czy było lepiej niż zwykle?
4. **Poprawka.** Propagacja wsteczna przybliża sieć do ruchów z przewagą dodatnią, a oddala od tych z ujemną.

Przykład: w tej samej chwili trzy autka zdobyły potem 10, 4 i 1 punkt. Średnia to 5, więc przewagi to +5, -1 i -4. Ruch pierwszego autka wzmacniamy, dwa pozostałe osłabiamy.

**Kiedy to się psuje:** gdy wszystkie jazdy dają tyle samo punktów. W autku z punktami tylko za metę nikt na początku nie dojeżdżał, więc wszyscy mieli 0, średnia była 0 i przewagi też 0. Sieć nie dostaje żadnej wskazówki i niczego się nie uczy.

### 7.3. PPO

Kod: [src/metody/ppo.py](../src/metody/ppo.py). Używany u chodzącego robota. To ulepszony REINFORCE (Schulman i in., 2017).

**Ulepszenie 1: krytyk.** Obok sieci, która steruje, uczy się druga sieć, która tylko **przewiduje, ile punktów robot jeszcze zdobędzie**. Ruch jest dobry, gdy wyszło więcej, niż krytyk się spodziewał. To dużo dokładniejsza ocena niż porównanie ze średnią. Krytyk pomaga tylko w nauce, na egzaminie go nie ma.

**Ulepszenie 2: hamulec.** Te same spacery wykorzystujemy do wielu małych poprawek. To oszczędne, ale ryzykowne, bo sieć mogłaby odjechać daleko od zachowania, na którym zebrano dane. Dlatego PPO pilnuje, żeby szansa na dany ruch nie opłacała się zmieniać o więcej niż 20% względem tej sprzed poprawek.

**Jedna runda nauki robota:**

1. 16 robotów idzie po 512 kroków, z lekko losowymi ruchami. To 8192 kroki symulatora.
2. Krytyk ocenia, które ruchy wyszły lepiej, niż się spodziewał. Punkty odległe w czasie liczą się mniej: te za sekundę warte są ok. 60%.
3. Zebrane dane przechodzimy 10 razy w paczkach po 256. Daje to 320 małych poprawek obu sieci.
4. Zbieramy nowe spacery i zaczynamy od nowa.

Przez całą naukę (20 mln kroków) takich rund jest ok. 2440, czyli razem ok. **780 tysięcy małych poprawek**. Ewolucja w tym samym budżecie ma ok. **420–760 pokoleń**. To dobra liczba do zapamiętania: ewolucja robi bardzo mało, ale za to mocno sprawdzonych ruchów.

### 7.4. Jak ewolucja uczy robota

Tak samo jak wszystkiego innego: 50 robotów idzie po jednej trasie, każdy dostaje sumę punktów i na tej podstawie powstaje następne pokolenie. Następne pokolenie idzie już po **nowej** trasie, żeby sieć nie wykuła jednej na pamięć.

## 8. Metody dodatkowe

### 8.1. Gradient zastępczy

Kod: ostatnia funkcja w [src/metody/gradient.py](../src/metody/gradient.py). Używany tylko w E5.

W E5 neurony są **włącznikami**: dają -1 albo 1 i nic pomiędzy. Taka funkcja jest płaska, więc jej gradient to zero. Propagacja wsteczna dochodzi do włącznika i dalej nie przechodzi. Uczy się tylko ostatnia warstwa, za włącznikami.

**Sztuczka:** w przód liczymy prawdziwy włącznik, a wstecz udajemy, że to był ściemniacz `tanh`. Kierunek nie jest dokładny, ale zwykle wystarcza, żeby uczyły się wszystkie warstwy.

Ewolucji włączniki prawie nie przeszkadzają, bo ona nigdy nie pyta o nachylenie.

### 8.2. Nagroda za nowość

Kod: [src/metody/nowosc.py](../src/metody/nowosc.py). Używana w labiryncie. Pomysł Lehmana i Stanleya (2011).

Metody uczą się tak samo jak zwykle, tylko **punkty są za co innego**: nie za bliskość mety, ale za dojście tam, gdzie nikt jeszcze nie był. O mecie nic nie wiedzą. Program tylko zapamiętuje obok najlepszą dotąd sieć.

- **Ewolucja:** nowość to średnia odległość do 15 najbliższych miejsc, w których roboty już kończyły.
- **Gradient:** punkt za wejście w dany kwadracik jest tym mniejszy, im częściej ktoś tam już był.

### 8.3. Losowanie, czyli punkt odniesienia

Kod: [src/metody/losowanie.py](../src/metody/losowanie.py). Używane w autku i labiryncie.

Zero uczenia: losuj nowe sieci i pamiętaj najlepszą. **Jeśli jakaś metoda nie jest wyraźnie lepsza od losowania, to nie wiadomo, czy w ogóle się czegoś uczy.** W autku losowanie prawie dorównało ewolucji i to zmieniło wniosek z całego eksperymentu.

## 9. Wszystkie metody obok siebie

| Metoda | Ile sieci | Skąd wie, co zmienić | Najważniejsze ustawienie | Gdzie użyta |
|---|---|---|---|---|
| SGD | 1 | dokładny gradient | krok uczenia | E1–E4 |
| Adam | 1 | dokładny gradient, z pamięcią | krok uczenia | E1–E5, E7, E8 |
| Gradient zastępczy | 1 | udawany gradient | krok uczenia | E5 |
| REINFORCE | 1 | czy po losowym ruchu było lepiej niż średnio | krok uczenia | E6, E9 |
| PPO | 1 i krytyk | czy było lepiej, niż krytyk się spodziewał | krok uczenia | E10 |
| Algorytm genetyczny | 50 | kto wypadł najlepiej | siła mutacji | wszędzie |
| Strategia ewolucyjna | 1 i 50 kopii | w którą stronę leżą lepsze kopie | krok uczenia | wszędzie |
| NEAT | 50, różnej budowy | kto wypadł najlepiej w swoim gatunku | siła mutacji | E1, E2 |
| Nagroda za nowość | jak w metodzie, którą zmienia | kto doszedł w nowe miejsce | jak w tej metodzie | E9 |
| Losowanie | 50 nowych co rundę | nie wie, zgaduje | rozrzut wag | E6, E9 |

---

# Część III. Trening i wyniki

## 10. Jak dokładnie wygląda jeden eksperyment

Weźmy Iris: 150 kwiatków, 4 wymiary, 3 gatunki. Po komendzie `uv run python run.py e2_iris` dzieje się to:

```mermaid
flowchart TD
    A["Strojenie: 5 wartości ustawienia, 3 próby każda"] --> B["Wybór najlepszej wartości według walidacji"]
    B --> C["30 powtórzeń, za każdym razem inny podział danych"]
    C --> D["Nauka: 5000 ewaluacji dla każdej metody"]
    D --> E["Co 50 ewaluacji próbny egzamin na walidacji"]
    E --> F["Zostaje sieć z najlepszego próbnego egzaminu"]
    F --> G["Test na kwiatkach, których nie widziała"]
    G --> H["Tabele, wykresy i testy statystyczne"]
```

**Krok 1. Strojenie.** Każda metoda ma jedno główne ustawienie. Sprawdzamy 5 wartości, każdą na 3 osobnych losowaniach, i wygrywa najmniejszy błąd na walidacji. Każda metoda dostaje **tyle samo prób**, bo inaczej wygrałaby ta, której poświęciliśmy więcej czasu. Na Breast Cancer algorytm genetyczny bez strojenia tracił do Adama 1,3 punktu, a po strojeniu tylko 0,4.

**Krok 2. Przygotowanie danych.** Każdą cechę przesuwamy i skalujemy tak, żeby miała średnią 0 i podobny rozrzut. Średnią liczymy tylko z danych do nauki. Gdybyśmy użyli wszystkich, trochę informacji o teście „wyciekłoby” do nauki.

**Krok 3. Nauka.** Wszystkie metody mają tę samą budowę sieci, te same dane, ten sam sposób losowania wag i ten sam budżet. Tylko NEAT sam buduje sieć, dlatego ma osobne porównanie.

**Krok 4. Próbne egzaminy.** Co 50 ewaluacji zapisujemy błąd na walidacji. Na końcu bierzemy sieć z najlepszego momentu.

**Krok 5. Test.** Wybrana sieć raz odpowiada na danych testowych. Ten wynik trafia do tabeli.

**Krok 6. Powtórzenia.** Całość powtarzamy 30 razy (w innych porównaniach 10 albo 20). Jedno uruchomienie to za mało, bo wynik zależy od szczęścia przy losowaniu wag i podziale danych.

**Ziarno losowości** to numer, od którego zależy całe losowanie. Ten sam numer daje zawsze te same „przypadkowe” liczby, więc każdy może powtórzyć wynik co do cyfry.

## 11. Skąd wiadomo, że różnica jest prawdziwa

Jeśli jedna metoda ma 97,6%, a druga 97,0%, to może być lepsza albo mieć szczęście. Rozstrzyga to test statystyczny.

**Wartość p** odpowiada na pytanie: *gdyby metody były tak naprawdę jednakowe, jak często przypadek dałby różnicę co najmniej tak dużą?* Mała wartość znaczy, że przypadek jest mało prawdopodobny. Zwyczajowa granica to 0,05.

| Test | Kiedy go używamy | Pomysł |
|---|---|---|
| **Wilcoxona** | dwie metody na tych samych podziałach danych | patrzy na różnice w parach: jak często i jak mocno jedna wygrywa |
| **t z poprawką** (Nadeau, Bengio) | tak samo, gdy powtórzenia dzielą te same dane | ostrożniejszy, bo powtórzenia są do siebie podobne |
| **Manna-Whitneya** | robot: każda nauka jest osobna | porównuje dwie grupy wyników bez łączenia w pary |
| **Friedmana i Nemenyiego** | wiele metod na wielu zbiorach | porównuje średnie miejsca metod |

**Poprawka Holma.** Gdy robimy wiele porównań naraz, łatwiej o fałszywy alarm. Przy 20 testach średnio jeden wyjdzie „istotny” przypadkiem. Poprawka zaostrza więc wymagania.

**Najważniejsze zdanie o statystyce:** *brak potwierdzonej różnicy nie znaczy, że metody są równe.* Znaczy tylko, że przy tylu powtórzeniach różnicy nie widać.

Obok średniej podajemy często **medianę**, czyli wynik środkowy. Jedno pechowe powtórzenie prawie jej nie zmienia.

## 12. Co pokazał każdy eksperyment

### E1. Czy to w ogóle działa: XOR, dwa księżyce, parzystość

**Zadania.** XOR znasz z rozdziału 2. Księżyce to dwie grupy punktów w kształcie półksiężyców, które trzeba rozdzielić linią. Parzystość to pytanie, czy wśród pięciu zer i jedynek jest nieparzysta liczba jedynek.

![Jak sieć dzieli punkty w trakcie uczenia](../porownania/e1_ksiezyce/mapa.png)

| | Adam | SGD | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|---|
| XOR: rozwiązane | 19/20 | 20/20 | 20/20 | 19/20 |
| XOR: ewaluacje do rozwiązania | do 50 | do 50 | 400 | 750 |
| Księżyce: trafność | 96,3% | 96,1% | 96,1% | 96,3% |
| Parzystość: rozwiązane | 20/20 | 20/20 | **0/20** | 16/20 |

**Co z tego wynika.** Wszystkie metody działają. Na księżycach jest remis. Na obrazku widać też przeuczenie: po 5000 ewaluacji granica Adama wygina się ostro do pojedynczych punktów, a trafność spada z 95,3% do 93,5%. Parzystość pokazuje, że nawet małe zadanie może być za trudne dla algorytmu genetycznego, bo zmiana jednej dowolnej liczby zawsze odwraca odpowiedź. Doszedł średnio do 88% poprawnych odpowiedzi i w tym budżecie nie zdążył dalej.

### E2. Małe prawdziwe zbiory: Iris, Wine, Breast Cancer

| Zbiór | Wagi | Adam | SGD | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|---|---|
| Iris (gatunek kwiatka) | 67 | 94,3% | 94,8% | 94,9% | 94,4% |
| Wine (odmiana winogron) | 139 | 97,6% | 97,7% | 94,8% | 96,8% |
| Breast Cancer (rodzaj guza) | 266 | 97,6% | 97,3% | 97,2% | 97,0% |

**Co z tego wynika.** W małych sieciach metody są prawie równe. Wyjątkiem jest algorytm genetyczny na Wine, ale nawet tej różnicy ostrożniejszy test nie potwierdza. Te zbiory są łatwe: prosty model bez warstwy ukrytej wypada na nich tak samo dobrze.

### E3. Coraz większa sieć: odręczne cyfry

Najważniejszy eksperyment w planie. To samo zadanie, a sieć rośnie od 160 do 38 410 wag.

![Trafność a wielkość sieci](../porownania/e3_skalowalnosc/skalowalnosc.png)

| Wagi | Adam | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|
| 160 | 73,6% | 43,7% | 54,7% |
| 610 | 94,8% | 87,7% | 95,2% |
| 2 410 | 97,0% | 91,1% | 96,4% |
| 9 610 | 97,2% | 88,3% | 96,7% |
| 38 410 | 96,6% | 91,8% | 95,8% |

**Co z tego wynika.**
- Od 610 wag strategia ewolucyjna **dorównuje** gradientowi, a algorytm genetyczny przegrywa zawsze. Rodzaj ewolucji ma więc ogromne znaczenie.
- Spodziewaliśmy się, że przewaga gradientu urośnie razem z siecią. W trafności tak się nie stało. Rośnie za to przewaga w **szybkości**: przy 610 wagach Adam potrzebuje ok. 4 razy mniej ewaluacji, a przy 38 410 co najmniej 23 razy mniej.

### E4. Duże i trudne: bazgroły

10 000 rysunków z gry Quick, Draw!, 10 rzeczy do rozpoznania, 52 650 wag.

| | Adam | SGD | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|---|
| Trafność | **75,5%** | 74,5% | 57,6% | 67,6% |
| Ewaluacje do 50% | do 50 | do 50 | 5125 | 2250 |

**Co z tego wynika.** Gradient wygrał w każdym z 10 powtórzeń i potwierdzają to oba testy. Na cyfrach przy podobnej wielkości sieci był remis, więc o porażce ewolucji decyduje nie sama wielkość, ale **trudność zadania**. Ewolucje do końca budżetu się poprawiały, więc z większym byłyby bliżej.

### E5. Gdy gradientu nie da się policzyć: włączniki zamiast ściemniaczy

| Zadanie | Wagi | Zwykły gradient | Gradient zastępczy | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|---|---|
| Księżyce | 33 | 83,5% | 95,4% | 95,1% | 95,6% |
| Cyfry | 160 | 21,1% | 37,5% | 35,5% | 35,6% |
| Cyfry | 610 | 39,6% | 92,3% | 75,9% | 84,1% |
| Cyfry | 2 410 | 74,9% | 96,2% | 83,2% | 92,3% |
| Cyfry | 9 610 | 92,4% | 96,4% | 84,3% | 94,1% |

**Co z tego wynika.** To najwyraźniejsza wygrana ewolucji w głównych eksperymentach: strategia ewolucyjna pokonała zwykły gradient przy każdej wielkości sieci. Ale wystarczy sztuczka z gradientem zastępczym i gradient znowu jest z przodu, od 610 wag w górę.

**Dlaczego duża sieć ratuje zwykły gradient?** Uczy się tylko ostatnia warstwa, ale gdy losowych włączników jest dużo, zawsze znajdą się wśród nich przydatne.

### NEAT na zadaniach z E1 i E2

Opis jest w punkcie 6.4. W skrócie: na 4 zadaniach z 6 sieci są 2–4 razy mniejsze i podobnie trafne, na XOR podobnej wielkości, a na parzystości NEAT się poddał.

### Zbiorczy wynik na sześciu zbiorach

| | Adam | SGD | Strategia ewolucyjna | Algorytm genetyczny |
|---|---|---|---|---|
| Średnie miejsce (1 to najlepsze) | **1,7** | 2,2 | 3,0 | 3,2 |

Gradienty mają lepsze miejsca, ale przy sześciu zbiorach test tego nie potwierdza (p = 0,14). Lepszy wniosek niż „gradient jest najlepszy” brzmi: *im trudniejsze zadanie, tym bardziej opłaca się gradient.*

### E6. Autko: nie ma klucza odpowiedzi

Jaką część nowego toru przejeżdża autko:

| Punkty | Gradient (REINFORCE) | Algorytm genetyczny | Strategia ewolucyjna | Losowanie |
|---|---|---|---|---|
| za każdy kawałek drogi | **99%** | 95% | 96% | 92% |
| za drogę, ale na końcu jazdy | 96% | 95% | 96% | 92% |
| tylko za metę | 7% | **96%** | 32% | 91% |

**Co z tego wynika.** Gdy punkty są tylko za metę, gradient nie ma się czego złapać: jego jedna sieć nigdy nie dojeżdża, więc wszystko jest warte zero. Algorytm genetyczny sprawdza wiele różnych sieci i wystarczy mu jedna, która dojedzie.

**Haczyk:** samo losowanie miało 91%. Zadanie jest więc łatwe i pomogło głównie **sprawdzanie wielu sieci**, a nie ich stopniowe ulepszanie.

### E7. Wiele rdzeni procesora

Ewolucja ocenia 50 niezależnych sieci, więc łatwo podzielić pracę. Na bazgrołach na 6 rdzeniach strategia ewolucyjna liczy 3,2 raza szybciej, a gradient 2 razy. To prawdziwa zaleta ewolucji, ale za mała, żeby dogonić gradient. Na malutkiej sieci dzielenie pracy szkodzi, bo samo rozdawanie zadań trwa dłużej niż ich liczenie.

### E8. Malowanie obrazu z pamięci

Sieć dostaje miejsce na obrazku i ma podać jego kolor. Wynik to podobieństwo na punktach, których nie widziała.

![Obrazy namalowane przez każdą metodę](../porownania/e8_obraz/obrazy.png)

| Obraz | Gradient | Algorytm genetyczny | Strategia ewolucyjna |
|---|---|---|---|
| Buźka | **99,8%** | 71,2% | 88,2% |
| Kwiat | **94,4%** | 75,8% | 88,5% |
| Pagoda | **95,9%** | 87,3% | 90,3% |
| Szachownica 8 na 8 | **99,5%** | 0,6% | 52,4% |

**Co z tego wynika.** Ewolucja łapie duże plamy, a gubi szczegóły. Dostaje jedną ocenę za cały obraz, a w niej małe oczy buźki prawie nic nie znaczą. Sprawdziliśmy to: gdy oczy i uśmiech liczyły się 10 razy mocniej, strategia ewolucyjna namalowała je dużo wyraźniej (84% zamiast 49%).

### E9. Labirynt z pułapką

Punkty są za bliskość mety, ale najkrótsza droga prowadzi w ślepy zaułek tuż obok niej. W ilu z 20 labiryntów robot doszedł do mety:

| Metoda | Bez pułapki | Z pułapką |
|---|---|---|
| Gradient (REINFORCE) | 18 | **0** |
| Algorytm genetyczny | 20 | 5 |
| Strategia ewolucyjna | 14 | **0** |
| Gradient za nowość | 18 | **15** |
| Ewolucja za nowość | 20 | **17** |
| Losowanie | 14 | 2 |

**Co z tego wynika.** Kto goni za metą, wpada w zaułek, bo każdy krok z powrotem zmniejsza punkty. Pomogła zmiana nagrody, i to obu rodzinom metod. *Gdy punkty prowadzą w pułapkę, ważniejsze od wyboru metody jest to, za co daje się punkty.*

### E10. Chodzący robot

Dwunożny robot, 24 czujniki, 4 silniki, 6020 wag, 20 milionów kroków symulatora na każdą naukę. „Umie chodzić” znaczy, że dochodzi do końca na co najmniej 90% nowych tras.

![Próbne egzaminy robota w trakcie nauki](../porownania/e10_chodzenie/krzywe.png)

| | Gradient (PPO) | Strategia ewolucyjna | Algorytm genetyczny |
|---|---|---|---|
| Umie chodzić, główne zawody | 1 z 5 | 3 z 5 | **4 z 5** |
| Umie chodzić, dogrywka z drugim ustawieniem | **4 z 5** | 1 z 5 | 1 z 5 |
| Kroki do pierwszego zdanego próbnego egzaminu, główne zawody | **1,5 mln** | 8 mln | 11 mln |

**Co z tego wynika.**
- Gradient uczy się dużo szybciej, ale z za dużym krokiem (0,003) po czasie **zapomina**, jak się chodzi. Z mniejszym (0,001) już nie.
- Ewolucja też jest wrażliwa: 3 razy większa wartość ustawienia zepsuła obie jej odmiany.
- Strojenie trwało 10 razy krócej niż zawody i nie wykryło, że krok 0,003 na dłuższą metę szkodzi. Ustawienie dobre na początku nauki nie musi być dobre na końcu.
- Powtórzeń jest tylko 5, więc test nie potwierdza różnicy w jakości chodzenia.

Dokładne opisy, razem z listą zastrzeżeń, są w folderach [porownania/](../porownania/).

## 13. Odpowiedź na pytanie z tematu pracy

**Czy metody ewolucyjne mogą być alternatywą dla propagacji wstecznej?**

> **Tak, ale nie wszędzie.** Na łatwiejszych zadaniach dają podobną jakość, tylko uczą się wolniej. Na trudnych przegrywają też jakością. Mają sens przede wszystkim tam, gdzie gradientu nie da się policzyć albo gdzie nagroda przychodzi tak rzadko, że gradient nie ma się czego złapać.

**Gdzie która metoda ma przewagę:**

| Przewaga gradientu | Przewaga ewolucji |
|---|---|
| trudne zadania i drobne szczegóły (E4, E8) | zablokowany gradient, gdy nie używa się sztuczki (E5) |
| liczba prób do dobrego wyniku (prawie wszędzie) | nagroda tylko na końcu, wystarczy jedna udana sieć (E6, algorytm genetyczny) |
| punkty przychodzące na bieżąco (E6) | łatwy podział pracy na wiele rdzeni (E7) |
| parzystość, czyli mała sieć, ale trudna reguła (E1) | może sama szukać budowy sieci (NEAT) |

**Hipotezy z planu:**

| Hipoteza | Wynik |
|---|---|
| **H1.** Przy dużych sieciach gradient wygrywa jakością i czasem | **Częściowo.** Na bazgrołach tak. Na cyfrach strategia ewolucyjna dorównuje mu jakością, ale nie czasem |
| **H2.** W małych sieciach ewolucja osiąga podobną jakość | **W większości tak.** Słabiej wypadł tylko algorytm genetyczny na Wine, a i to nie jest pewne |
| **H3.** Gdy gradientu nie da się policzyć, ewolucja jest lepsza | **Częściowo.** Lepsza od zwykłego gradientu, ale zwykle nie od zastępczego |
| **H4.** NEAT znajduje mniejsze sieci | **Częściowo.** Na 4 zadaniach z 6 |
| **H5.** Przewaga gradientu rośnie z liczbą wag | **W trafności nie, w szybkości nauki tak** |

Hipoteza, która się nie potwierdziła, to nie porażka. To pełnoprawny wynik.

---

# Część IV. Do nauki

## 14. Ściąga

### Każda metoda w dwóch zdaniach

- **SGD:** liczy, w którą stronę błąd rośnie dla każdej wagi, i robi krok w przeciwną. Jeden krok długości ustalonej z góry.
- **Adam:** SGD z rozpędem i osobną długością kroku dla każdej wagi. Zwykle szybciej i pewniej dochodzi do celu.
- **Algorytm genetyczny:** 50 sieci, najlepsze zostają rodzicami, dzieci mieszają ich wagi i dostają losowe zmiany. Dwie najlepsze przechodzą bez zmian.
- **Strategia ewolucyjna:** jedna sieć i 50 jej lekko zmienionych kopii. Sieć przesuwa się w stronę tych kopii, którym poszło lepiej.
- **NEAT:** ewolucja, która zaczyna od najprostszej sieci i sama dokłada neurony i połączenia. Gatunki chronią nowe pomysły, zanim zdążą się dopracować.
- **REINFORCE:** gradient dla zadań bez klucza odpowiedzi: rusza się trochę losowo i wzmacnia ruchy, po których było lepiej niż średnio.
- **PPO:** ulepszony REINFORCE z krytykiem, który przewiduje punkty, i z hamulcem, który nie pozwala na zbyt duże zmiany naraz.
- **Gradient zastępczy:** w przód używa prawdziwego włącznika, a wstecz udaje, że to ściemniacz.
- **Nagroda za nowość:** punkty za dojście tam, gdzie nikt nie był, zamiast za zbliżanie się do celu.

### Kiedy co wybrać

| Sytuacja | Wybór |
|---|---|
| jest klucz odpowiedzi i zwykła sieć | Adam |
| neurony są włącznikami | gradient zastępczy, a bez dostępu do wnętrza sieci strategia ewolucyjna |
| punkty na bieżąco, brak klucza | PPO |
| punkty dopiero za pełny sukces | algorytm genetyczny |
| punkty prowadzą w ślepy zaułek | zmień nagrodę, np. na nowość |
| nie wiesz, jak duża ma być sieć, a zadanie jest proste | NEAT |

To wnioski z naszych zadań, a nie prawa ogólne.

### Liczby warte zapamiętania

- **50** sieci w pokoleniu, **2** w elicie, turniej z **3**.
- **5000** ewaluacji to 5000 poprawek gradientem albo **100** pokoleń ewolucji.
- **52 650** wag w największej sieci (bazgroły), wynik **75,5%** do **67,6%** i **57,6%**.
- **96% do 7%**: algorytm genetyczny i gradient w autku z punktami tylko za metę. Losowanie miało tam **91%**.
- **17 i 15 z 20**: labirynty z pułapką przejrzane za nowość. Bez niej **5 i 0**.
- **ok. 780 tysięcy** poprawek PPO kontra **ok. 420–760** pokoleń ewolucji w nauce robota.

### Pięć zdań, które streszczają całą pracę

1. Gradient wie, w którą stronę zmienić każdą wagę, a ewolucja wie tylko, która sieć wypadła lepiej.
2. Dlatego gradient potrzebuje dużo mniej prób, zwłaszcza w dużych sieciach.
3. Na łatwych zadaniach jakość jest podobna, a na trudnych gradient jest lepszy.
4. Ewolucja wygrywa tam, gdzie gradient jest zablokowany albo nagroda jest bardzo rzadka.
5. Rodzaj ewolucji i dobór ustawień często znaczą tyle samo co wybór między gradientem a ewolucją.

## 15. Pytania na obronę

**Podstawy**

**1. Czym różni się propagacja wsteczna od spadku gradientowego?**
Propagacja wsteczna to sposób **liczenia** gradientu. Spadek gradientowy (SGD, Adam) to sposób **użycia** go do poprawiania wag.

**2. Dlaczego ewolucja potrzebuje więcej prób?**
Bo dostaje mniej informacji. Gradient z jednej próby wie, co zrobić z każdą z 52 650 wag. Ewolucja z jednej próby dostaje jedną liczbę.

**3. Dlaczego porównanie jest w ewaluacjach, a nie w sekundach?**
Bo sekundy zależą od komputera i programu, a ewaluacje nie. Ewaluacja gradientu jest jednak droższa, bo dochodzi przejście wstecz, więc podajemy oba.

**4. Skąd wiadomo, że porównanie jest uczciwe?**
Ta sama sieć, dane, sposób losowania wag i budżet, tyle samo prób strojenia, wiele powtórzeń i test, który nie wpływa na żadną decyzję. Schemat ustaliliśmy przed ostatecznym liczeniem.

**5. Po co walidacja, skoro jest test?**
Gdyby test wybierał sieć albo ustawienia, wynik byłby zawyżony, bo wybralibyśmy to, co akurat na nim poszło dobrze. Test ma tylko mierzyć.

**Metody**

**6. Czy strategia ewolucyjna to nie jest po prostu gradient?**
Szacuje kierunek podobny do gradientu, ale z samych ocen, bez pochodnych i bez zaglądania do sieci. Dlatego działa też tam, gdzie propagacja wsteczna nie działa.

**7. Po co krzyżowanie, skoro może zepsuć sieć?**
Pozwala połączyć zalety dwóch sieci. Ma jednak znaną wadę: dwie sieci mogą robić to samo innymi neuronami, a wtedy mieszanka nie robi nic dobrego. Nie sprawdzaliśmy osobno, ile daje samo krzyżowanie.

**8. Po co elita?**
Żeby najlepszy wynik nie przepadł przez losowe zmiany. Bez niej błąd najlepszej sieci mógłby rosnąć.

**9. Dlaczego NEAT ma gatunki?**
Nowy neuron zwykle najpierw pogarsza wynik. W gatunku taka sieć konkuruje z podobnymi i ma czas się poprawić.

**10. Czym PPO różni się od REINFORCE?**
Ma krytyka, który ocenia ruchy dokładniej, i ogranicza wielkość zmian, dzięki czemu może użyć tych samych danych do wielu poprawek.

**11. Dlaczego gradient zastępczy działa, skoro jest nieprawdziwy?**
Bo nie musi być dokładny, wystarczy, że zwykle wskazuje dobrą stronę. Włącznik i `tanh` rosną w tym samym kierunku.

**Wyniki**

**12. Jaki jest najważniejszy wynik?**
Ewolucja może zastąpić gradient na łatwiejszych zadaniach kosztem większej liczby prób, a na trudnych nie. O wyniku decyduje trudność zadania i rodzaj ewolucji, a nie sama liczba wag.

**13. Co było zaskoczeniem?**
Że przewaga gradientu w trafności nie rośnie razem z siecią (H5). Strategia ewolucyjna dorównuje mu na cyfrach nawet przy 38 410 wagach.

**14. W czym ewolucja ma jednoznaczną przewagę?**
W sieci z włącznikami nad zwykłym gradientem: strategia ewolucyjna wygrała przy każdej wielkości, w każdym z 10 powtórzeń. I w autku z punktami tylko za metę, gdzie algorytm genetyczny wygrał 20 na 20. W obu przypadkach są zastrzeżenia: gradient zastępczy i losowanie.

**15. W czym gradient ma jednoznaczną przewagę?**
W trudnym rozpoznawaniu bazgrołów i w malowaniu szczegółów, 10 na 10 powtórzeń, oraz niemal wszędzie w liczbie potrzebnych prób.

**16. Czy w autku ewolucja naprawdę się uczyła?**
Tego nie da się tam potwierdzić, bo samo losowanie wypadło niewiele gorzej. Dlatego powstał trudniejszy labirynt, w którym losowanie przeszło tylko 2 z 20.

**17. Dlaczego robot uczony gradientem zapomniał, jak się chodzi?**
Krok uczenia był za duży na tak długą naukę. Z mniejszym krokiem do tego nie doszło.

**18. Czy dogrywka u robota nie jest dobieraniem wyniku?**
Byłaby, gdyby drugą szansę dostał tylko gradient albo gdybyśmy podmienili główny wynik. Dostały ją wszystkie metody, główny wynik się nie zmienił, a w opisie jest napisane, że dogrywka powstała po obejrzeniu pierwszych wyników.

**Ograniczenia**

**19. Jakie są słabości badań?**
Większość zadań jest łatwa, sieci są małe jak na dzisiejsze czasy, stroiliśmy po jednym ustawieniu na metodę, a robot ma tylko 5 powtórzeń. Ewolucje często nie skończyły się uczyć przed końcem budżetu.

**20. Czy z większym budżetem ewolucja by dogoniła?**
Różnica by zmalała, ale nie wiadomo, czy do zera. W pojedynczych próbach malowania obrazu z 10 razy większym budżetem nadal była za gradientem.

**21. Dlaczego nie użyto karty graficznej?**
Sieci są małe i procesor wystarcza. Karta mogłaby zmienić czasy, ale nie liczbę ewaluacji.

**22. Co warto zbadać dalej?**
Większe sieci i budżety, inne odmiany ewolucji (np. CMA-ES), trudniejsze zadania bez gradientu zastępczego i łączenie obu podejść, np. ewolucja na start, a gradient do dopracowania.

## 16. O czym łatwo powiedzieć źle

| Źle | Dobrze |
|---|---|
| „Ewolucja jest gorsza” | „Ewolucja potrzebuje więcej prób, a na trudnych zadaniach daje gorszą jakość” |
| „Metody są równe, bo p = 0,5” | „Nie widać różnicy przy tylu powtórzeniach” |
| „p = 0,03 znaczy 97% pewności, że metoda jest lepsza” | „Gdyby metody były jednakowe, tak duża różnica zdarzyłaby się w ok. 3% przypadków” |
| „Ewolucja się nie przeucza” | „Zwykle przeucza się wolniej, ale strategia ewolucyjna na księżycach i Iris też się przeuczyła” |
| „Ewolucja wygrała w autku” | „Algorytm genetyczny wygrał z gradientem, ale nie wyraźnie z losowaniem” |
| „NEAT znajduje najmniejszą sieć” | „NEAT zwykle miał mniejszą sieć niż ręczna, czasem dlatego, że prawie nic nie dobudował” |
| „Gradient zapomina chodzenie” | „Gradient z za dużym krokiem zapomina” |
| „Adam w strategii ewolucyjnej liczy gradient” | „Adam tylko wygładza kroki, a kierunek jest zgadywany z rankingu” |
| „Niższy błąd to lepsza sieć” | „Liczy się wynik na danych, których sieć nie widziała” |

## 17. Sprawdź się

Spróbuj odpowiedzieć na głos, a potem rozwiń odpowiedź.

<details>
<summary>1. Ile wag ma sieć z 4 wejściami, 8 neuronami ukrytymi i 3 wyjściami?</summary>

`4 · 8 + 8 = 40` i `8 · 3 + 3 = 27`, razem **67**. To sieć do Iris.
</details>

<details>
<summary>2. Waga to 2, gradient to 5, krok uczenia to 0,1. Ile wynosi nowa waga w SGD?</summary>

`2 - 0,1 · 5 = 1,5`. Gradient jest dodatni, więc waga maleje.
</details>

<details>
<summary>3. Budżet to 10 000 ewaluacji, a populacja ma 50 sieci. Ile będzie pokoleń?</summary>

`10 000 / 50 = 200`.
</details>

<details>
<summary>4. Błąd na danych do nauki spada, a na walidacji rośnie. Co się dzieje i co robimy?</summary>

To przeuczenie. Bierzemy sieć z momentu, w którym błąd na walidacji był najmniejszy.
</details>

<details>
<summary>5. Dlaczego przy punktach tylko za metę REINFORCE niczego się nie nauczył?</summary>

Żadna jazda nie dawała punktów, więc żaden ruch nie był lepszy od średniej. Wszystkie przewagi były zerowe i poprawka też.
</details>

<details>
<summary>6. Dlaczego w tym samym zadaniu algorytm genetyczny dał radę, a strategia ewolucyjna zwykle nie?</summary>

Algorytmowi genetycznemu wystarczy jedna sieć, która dojedzie, bo zostanie rodzicem. Strategia ma jedną sieć i jej bardzo podobne kopie. Gdy żadna nie dojeżdża, wszystkie mają ten sam wynik i nie widać kierunku.
</details>

<details>
<summary>7. Dlaczego sieć z włącznikami i 9610 wagami uczy się zwykłym gradientem całkiem dobrze, a z 610 wagami słabo?</summary>

W obu uczy się tylko ostatnia warstwa. Przy 128 losowych włącznikach jest z czego wybierać, a przy 8 nie.
</details>

<details>
<summary>8. Wymień trzy rzeczy, które muszą być takie same, żeby porównanie było uczciwe.</summary>

Na przykład: sieć, dane, budżet ewaluacji, sposób losowania wag, liczba prób strojenia, sprzęt przy pomiarze czasu.
</details>

<details>
<summary>9. Dlaczego ewolucja gubi oczy buźki?</summary>

Dostaje jedną ocenę za cały obraz, a oczy i uśmiech to tylko 6% punktów. Namalowanie ich prawie nie zmienia oceny, więc ginie w większych różnicach.
</details>

<details>
<summary>10. Powiedz jednym zdaniem, czym różni się SGD od Adama.</summary>

SGD robi krok wprost według ostatniego gradientu, a Adam uśrednia ostatnie gradienty i dobiera długość kroku osobno dla każdej wagi.
</details>

### W jakiej kolejności się uczyć

1. **Rozdziały 1–2** i przykład XOR. Umiesz policzyć wagi i wyjaśnić, co to błąd.
2. **Rozdział 3.** Przelicz samodzielnie na kartce przykłady z 3.2 i 3.3.
3. **Rozdziały 4–5.** Opowiedz komuś różnicę między algorytmem genetycznym a strategią ewolucyjną.
4. **Rozdziały 10–11.** Umiesz obronić uczciwość porównania.
5. **Rozdziały 12–13** razem ze stroną: `uv run streamlit run app.py`. Zakładki „Na żywo”, „Autko”, „Labirynt” i „Robot” pokazują to samo w ruchu.
6. **Rozdziały 6–8**, czyli trudniejsze metody.
7. **Kod.** Zacznij od `genetyczny.py` i `gradient.py`. Są krótkie i mają opisane kroki.
8. **Rozdziały 14–17** kilka razy, aż odpowiesz bez zaglądania.

## 18. Słowniczek

| Słowo | Co znaczy |
|---|---|
| **waga** | jedno pokrętło sieci; liczba, przez którą mnoży się sygnał |
| **bias** | liczba dodawana w neuronie, przesuwa jego próg |
| **funkcja aktywacji** | zamienia sumę w neuronie na wyjście; u nas `tanh` albo włącznik |
| **warstwa ukryta** | neurony między wejściem a wyjściem |
| **błąd (funkcja straty)** | jedna liczba mówiąca, jak bardzo sieć się myli |
| **entropia krzyżowa** | błąd, który mocno karze pewne siebie pomyłki |
| **gradient** | dla każdej wagi: jak zmieni się błąd, gdy ją lekko zwiększyć |
| **propagacja wsteczna** | szybkie policzenie gradientu wszystkich wag, od końca sieci do początku |
| **krok uczenia** | jak duże zmiany robi metoda za jednym razem |
| **minimum lokalne** | dolinka, z której każdy mały krok prowadzi pod górę, choć gdzieś jest głębsza |
| **przeuczenie** | wykucie danych na pamięć; na nowych jest gorzej |
| **ewaluacja** | jedna sieć raz rozwiązuje całą porcję danych do nauki |
| **budżet** | ile ewaluacji dostaje każda metoda |
| **populacja, pokolenie** | grupa sieci; jedna runda ich oceny i wymiany |
| **selekcja, turniej** | wybór rodziców; najlepszy z kilku wylosowanych |
| **krzyżowanie, mutacja, elita** | mieszanie wag rodziców; losowe zmiany; najlepsi przechodzą bez zmian |
| **neuroewolucja** | uczenie sieci neuronowych ewolucją |
| **szum** | jak bardzo losowo zmieniamy kopie albo ruchy |
| **uczenie nadzorowane** | jest klucz odpowiedzi |
| **uczenie ze wzmocnieniem** | nie ma klucza, są tylko punkty |
| **krytyk** | druga sieć w PPO, która przewiduje, ile będzie punktów |
| **hiperparametr** | ustawienie metody, którego sieć sama się nie uczy, np. krok uczenia |
| **strojenie** | szukanie dobrej wartości takiego ustawienia |
| **ziarno losowości** | numer, dzięki któremu losowanie da się powtórzyć |
| **mediana** | środkowy wynik po ustawieniu od najmniejszego do największego |
| **wartość p** | jak często przypadek dałby co najmniej taką różnicę, gdyby metody były jednakowe |

## 19. Źródła

- Rumelhart, Hinton, Williams (1986) – propagacja wsteczna
- Kingma, Ba (2015) – Adam
- Montana, Davis (1989) – jedno z pierwszych porównań algorytmu genetycznego z propagacją wsteczną
- Salimans i in. (2017) – strategia ewolucyjna, z której korzystamy
- Stanley, Miikkulainen (2002) – NEAT
- Williams (1992) – REINFORCE
- Schulman i in. (2017) – PPO
- Lehman, Stanley (2011) – nagroda za nowość
- Nadeau, Bengio (2003) oraz Demšar (2006) – testy statystyczne

Dłuższa lista jest w [planie pracy](PLAN_PRACY.md), w punkcie 8. Ten dokument to pomoc do nauki. W pracy każde twierdzenie trzeba podeprzeć źródłem albo własnym wynikiem.
