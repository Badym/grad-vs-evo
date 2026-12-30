# E5: Cyfry bez gradientu

## Pytanie

Czy ewolucja wygrywa na trudniejszym zadaniu, gdy neurony są włącznikami? Czy zależy to od wielkości sieci?

## Ustawienia

| | |
|---|---|
| Dane | 1797 odręcznych cyfr (0-9), obrazki 8 na 8 punktów |
| Podział | 1079 do nauki, 359 do walidacji, 359 do testu |
| Sieć | 64 wejścia, jedna warstwa ukryta, 10 wyjść |
| Neurony ukryte | włączniki: dają tylko -1 albo 1 (funkcja skokowa zamiast tanh) |
| Wielkości | 2, 8, 32 i 128 neuronów ukrytych, czyli od 160 do 9610 wag |
| Gradient (Adam) | prawdziwy gradient; włącznik go blokuje, więc uczy się tylko warstwa wyjściowa |
| Gradient zastępczy (Adam) | przy liczeniu gradientu udaje, że włącznik to tanh |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | dla każdej wielkości sieci po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innym podziałem danych; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Podział danych, budżet i strojenie są takie same jak w [e3_skalowalnosc](../e3_skalowalnosc/README.md), więc wyniki można zestawić. Co 100 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Trafność a wielkość sieci](skalowalnosc.png)

![Przebieg uczenia](krzywe.png)

![Czas uczenia](czas.png)

Średnia trafność na teście:

| Wagi | Gradient (Adam) | Gradient zastępczy (Adam) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| 160 | 21,1% | **37,5%** | 35,5% | 35,6% |
| 610 | 39,6% | **92,3%** | 75,9% | 84,1% |
| 2 410 | 74,9% | **96,2%** | 83,2% | 92,3% |
| 9 610 | 92,4% | **96,4%** | 84,3% | 94,1% |

Pełna tabela: [podsumowanie.csv](podsumowanie.csv), testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Strategia ewolucyjna wygrywa ze zwykłym gradientem przy każdej wielkości sieci**, w każdym z 10 powtórzeń. Potwierdza to też ostrożniejszy test t (p od 0,00002 do 0,04). To najwyraźniejsza przewaga ewolucji w E1–E5.
- Przewaga jest największa w małych sieciach (44 punkty procentowe przy 610 wagach), a przy 9610 wagach maleje do 2 punktów. Przy tylu losowych włącznikach wystarczy prawie nauczyć samą warstwę wyjściową.
- **Gradient zastępczy jest najlepszy od 610 wag w górę**, o 2 do 8 punktów nad strategią ewolucyjną. Przy 610 wagach ostrożniejszy test tego nie potwierdza (p = 0,09), a przy 160 wagach różnicy nie widać.
- Hipoteza H3 potwierdza się wobec zwykłego gradientu. Nie potwierdza się wobec gradientu zastępczego.
- Rodzaj ewolucji znowu ma znaczenie: algorytm genetyczny przy największej sieci przegrywa nawet ze zwykłym gradientem.

## Na co uważać

- Ewolucje na końcu budżetu nadal się uczyły, więc z większym budżetem miałyby lepszy wynik.
- Progi włączników startują od zera, a zwykły gradient nie umie ich zmienić. Sprawdzono też start z progami dobranymi do danych: zwykły gradient osiągnął wtedy 24%, 46%, 78% i 92% dla kolejnych wielkości, czyli nadal mniej niż strategia ewolucyjna.
- Gradient zastępczy wymaga znajomości wnętrza sieci. Gdy znany jest tylko jej wynik (czarna skrzynka), nie da się go użyć, a ewolucję tak. Tego przypadku to porównanie nie sprawdza.
- Strojenie i porównanie dzielą te same 1797 cyfr, tylko inaczej wylosowane. Dotyczy to wszystkich metod tak samo.
- Ewaluacja gradientu to przejście w przód i wstecz, a ewolucji tylko w przód. Dlatego obok jest też czas.
- W pierwszej wersji była tylko jedna ewolucja, algorytm genetyczny. Wygrywał ze zwykłym gradientem do 2410 wag, ale nie przy największej sieci.

## Jak powtórzyć

Trwa ok. 11 minut (na Ryzen 5 9600X).

```
uv run python run.py e5_cyfry
```
