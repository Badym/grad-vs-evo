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
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Strojenie | dla każdej wielkości sieci po 5 wartości na metodę; wybór według walidacji, 3 osobne ziarna |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innym podziałem danych; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Podział danych, budżet i strojenie są takie same jak w [e3_skalowalnosc](../e3_skalowalnosc/README.md), więc wyniki można zestawić. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Trafność a wielkość sieci](skalowalnosc.png)

![Przebieg uczenia](krzywe.png)

![Czas uczenia](czas.png)

Średnia trafność na teście:

| Wagi | Gradient (Adam) | Gradient zastępczy (Adam) | Ewolucja (GA) |
|---|---|---|---|
| 160 | 21,1% | 37,5% | 35,5% |
| 610 | 39,6% | 92,3% | 75,9% |
| 2 410 | 74,9% | 96,2% | 83,2% |
| 9 610 | 92,4% | 96,4% | 84,3% |

Pełna tabela: [podsumowanie.csv](podsumowanie.csv), testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Ewolucja wygrywa ze zwykłym gradientem przy małych sieciach** (160 i 610 wag), w każdym z 10 powtórzeń. Przy 610 wagach ma 76% trafności, a gradient 40%.
- **Przy największej sieci jest odwrotnie:** zwykły gradient jest lepszy o 8 punktów procentowych, też w każdym powtórzeniu. Przy 128 losowych włącznikach wystarczy nauczyć samą warstwę wyjściową.
- **Gradient zastępczy jest najlepszy** od 610 wag w górę, w każdym powtórzeniu, o 12 do 16 punktów nad ewolucją. Przy 160 wagach jego przewaga nad ewolucją (2 punkty) nie jest pewna: ostrożniejszy test t daje p = 0,25.
- Hipoteza H3 potwierdza się tylko częściowo: ewolucja jest lepsza od zwykłego gradientu, dopóki sieć jest mała, a z gradientem zastępczym nie wygrywa nigdzie.
- Włączniki prawie nie szkodzą gradientowi zastępczemu. Przy 2410 wagach ma 96,2%, a zwykły gradient w sieci z płynnymi neuronami 97,0%. Ewolucja traci więcej: 83,2% zamiast 91,1%.

## Na co uważać

- Przy 2410 wagach przewaga ewolucji nad zwykłym gradientem (8 punktów, lepsza w 9 z 10 powtórzeń i jeden remis) jest mniej pewna. Ostrożniejszy test t daje p = 0,03, a przy 12 porównaniach naraz to za mało, żeby uznać ją za pewną.
- Ewolucja na końcu budżetu nadal się uczyła, więc z większym budżetem miałaby lepszy wynik.
- Progi włączników startują od zera, a zwykły gradient nie umie ich zmienić. Sprawdzono też start z progami dobranymi do danych: zwykły gradient osiągnął wtedy 24%, 46%, 78% i 92% dla kolejnych wielkości, więc wnioski się nie zmieniają.
- Gradient zastępczy wymaga znajomości wnętrza sieci. Gdy znany jest tylko jej wynik (czarna skrzynka), nie da się go użyć, a ewolucję tak. Tego przypadku to porównanie nie sprawdza.
- Strojenie i porównanie dzielą te same 1797 cyfr, tylko inaczej wylosowane. Dotyczy to wszystkich metod tak samo.
- Ewaluacja gradientu to przejście w przód i wstecz, a ewolucji tylko w przód. Dlatego obok jest też czas.

## Jak powtórzyć

Trwa ok. 9 minut (na Ryzen 5 9600X).

```
uv run python run.py e5_cyfry
```
