# E4: Bazgroły (Quick, Draw!)

## Pytanie

Czy ewolucja radzi sobie z dużym, trudnym zadaniem: prawdziwymi bazgrołami ludzi i siecią o ponad 50 tysiącach wag? Czy pomaga jej mądrzejszy algorytm?

## Ustawienia

| | |
|---|---|
| Dane | 10 000 rysunków z gry Quick, Draw!, po 1000 na rzecz, obrazki 28 na 28 punktów |
| Rzeczy | kot, pies, ryba, motyl, rower, samolot, auto, dom, drzewo, gitara |
| Podział | 6000 do nauki, 2000 do walidacji, 2000 do testu |
| Sieć | 784 wejścia, dwie warstwy ukryte (64 i 32 neurony, tanh), 10 wyjść = 52 650 wag |
| Gradient | Adam |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Strategia ewolucyjna | jedna sieć i 50 jej zmienionych kopii (szum 0,05); sieć przesuwa się w stronę najlepszych kopii |
| Strojenie | po 5 wartości na metodę: krok uczenia albo siła mutacji; wybór według walidacji, 3 osobne ziarna |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innym podziałem danych; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Odpowiedzi sieci na przykładowe rysunki](przyklady.png)

![Trafność na danych testowych](trafnosc.png)

![Pomyłki](pomylki.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|
| Trafność na teście (średnia) | **75,5%** | 57,6% | 67,6% |
| Trafność na teście (najgorsze powtórzenie) | 73,8% | 55,9% | 65,8% |
| Ewaluacje do 50% (mediana) | do 50 | 5125 | 2250 |
| Ewaluacje do 65% (mediana) | do 50 | nie osiągnięto | 6825 |
| Czas do 50% | do 0,7 s | ok. 37 s | ok. 16 s |
| Najlepszy próbny egzamin (mediana ewaluacji) | 50 | 9875 | 10 000 |
| Czas całego budżetu | ok. 129 s | ok. 73 s | ok. 70 s |

Zgadywanie na ślepo daje 10%. Czas do 50% to przeliczenie z czasu całego budżetu na jednym rdzeniu procesora. Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- Gradient wygrał w każdym z 10 powtórzeń: o 8 punktów procentowych ze strategią ewolucyjną i o 18 z algorytmem genetycznym. Wszystkie różnice potwierdza też ostrożniejszy test t (p < 0,001).
- **Rodzaj ewolucji ma duże znaczenie.** Strategia ewolucyjna była lepsza od algorytmu genetycznego o 10 punktów, też w każdym powtórzeniu. Słaby wynik algorytmu genetycznego nie znaczy więc, że cała ewolucja jest tak słaba.
- Największa różnica jest w szybkości. Gradient ma najlepszą sieć już przy pierwszym próbnym egzaminie, a obie ewolucje uczą się aż do końca budżetu.
- Gradient szybko się przeucza: bez walidacji na końcu miałby 73,6%. Przy ewolucjach w tym budżecie przeuczenia nie widać.
- Wszystkie metody mają kłopot z tym samym: najtrudniejszy jest pies, potem kot, i często są mylone ze sobą.

## Na co uważać

- Ewolucje nie skończyły się uczyć, więc większy budżet zmniejszyłby różnicę. Nie wiadomo, czy do zera.
- Najlepszy moment gradientu mógł wypaść jeszcze przed 50. ewaluacją, a wybrany krok (0,01) jest największy ze sprawdzanych. Wynik gradientu może być więc trochę zaniżony, co nie zmienia zwycięzcy.
- Regresja logistyczna, czyli model bez warstw ukrytych, ma średnio 72,1% (3 podziały). Gradient jest trochę powyżej, a obie ewolucje poniżej.
- W zbiorze są rysunki niedokończone i nie na temat, więc 100% jest nieosiągalne.
- Strojono po jednym ustawieniu na metodę. Szum strategii ewolucyjnej i wielkość populacji były stałe.
- Strojenie i porównanie dzielą te same rysunki, tylko inaczej wylosowane. Dotyczy to wszystkich metod tak samo.
- Ewaluacja gradientu to przejście w przód i wstecz, a ewolucji tylko w przód. Dlatego obok jest też czas.

## Skąd są dane

[Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), Google, licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Użyto pierwszych 1000 rysunków z każdego pliku. Program pobiera je sam przy pierwszym uruchomieniu (ok. 8 MB) i sprawdza, czy są identyczne.

## Jak powtórzyć

Trwa ok. 36 minut (na Ryzen 5 9600X).

```
uv run python run.py e4_bazgroly
```
