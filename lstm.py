"""
metin uretimi
lstm train with text data
text data = gpt ile olustur
"""

# import libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# egitim verisi olustur (chatgpt ile)
texts = [
    "Bugün hava çok güzel, dışarıda yürüyüş yapmayı düşünüyorum.",
    "Kitap okumak beni gerçekten mutlu ediyor.",
    "Yeni bir dizi izlemeye başladım, çok ilginç.",
    "Akşam yemeği için pizza sipariş edeceğim, çok canım çekti.",
    "Herkesle kahve içmek için buluşmak istiyorum.",
    "Sonunda tatil planımı yapabildim, çok heyecanlıyım.",
    "Bu sabah kahvemi içerken yağmur yağıyordu, çok huzurluydu.",
    "Güzel bir gün geçirmek için yürüyüş yapmaya karar verdim.",
    "Bugün biraz spor yaparak enerjimi artırmaya çalışacağım.",
    "Kendi başıma vakit geçirmeyi çok seviyorum, bazen yalnız kalmak iyi geliyor.",
    "Sabah kahvaltısını dışarıda yapmayı tercih ettim.",
    "Çalışma odasında sessizliğin keyfini çıkarıyorum.",
    "Güzel bir film izlemek istiyorum, ancak bir türlü karar veremedim.",
    "Bugün arkadaşlarımla sinemaya gitmeyi düşünüyorum.",
    "Hafta sonu için bir tatil planım var, çok heyecanlıyım.",
    "Kütüphanede çok güzel bir kitap buldum, hemen okumaya başladım.",
    "Bugün çok yoğun bir gün geçirdim, şimdi biraz dinlenmek istiyorum.",
    "Güne başlamak için kahvemi içiyorum.",
    "Hava çok soğuk, kalın bir mont giymek zorundayım.",
    "Yeni telefon almak için mağazayı gezdim, birkaç model beğendim.",
    "Çalışma masamda biraz düzenlemeler yapıyorum.",
    "Bugün çok yoruldum, ancak işlerimi tamamlamanın verdiği huzur çok güzel.",
    "Birkaç arkadaşım yeni bir oyun aldı, birlikte oynayacağız.",
    "Kendime biraz zaman ayırıp yürüyüş yapmayı düşünüyorum.",
    "Bugün biraz sağlıklı yemekler yemeye karar verdim.",
    "Köpeğimle uzun bir yürüyüş yaptım, çok eğlendik.",
    "Yaz tatili için deniz kenarında bir yer planlıyorum.",
    "Akşamları genellikle sessiz bir ortamda kitap okumayı severim.",
    "Bugün biraz daha erken kalkıp işe başladım, verimli geçiyor.",
    "Yeni aldığım laptopumla çalışmak çok keyifli.",
    "Bu akşam evde rahatlayıp film izlemeyi düşünüyorum.",
    "Hafta sonu için arkadaşlarım beni pikniğe davet etti.",
    "Sonunda istediğim kitabı aldım, hemen okumaya başlayacağım.",
    "Yeni aldığım ayakkabıları bugün ilk defa giydim, çok rahat.",
    "Birkaç gündür spor salonuna gitmeyi ihmal ettim, bugün gitmeye karar verdim.",
    "Kışın kar yağarken evde olmak çok huzur verici.",
    "Bir süreliğine dijital detoks yapmayı düşünüyorum.",
    "Bugün çok üretken hissediyorum, işlerimi hızlıca hallettim.",
    "Sonunda yeni telefonum geldi, çok mutluyum.",
    "Yavaşça yaz mevsimi yaklaşırken dışarıda olmak çok keyifli.",
    "Bugün biraz müzik dinleyerek çalışmayı tercih ettim.",
    "Yeni başladığım kurs gerçekten çok eğlenceli.",
    "Bu sabah güneş doğarken manzara çok güzeldi.",
    "Çok lezzetli bir yemek yaptım, çok beğenildi.",
    "Yavaş yavaş yaz tatili planımı yapıyorum.",
    "Bugün yoğun bir gün geçireceğim, çok işim var.",
    "Akşam yemeğini dışarıda yemeyi planlıyorum.",
    "Yeni aldığım çantayı çok beğendim, oldukça kullanışlı.",
    "Bu sabah yoga yaparak güne başladım.",
    "Çok eğlenceli bir bulmaca çözdüm, beynimi çalıştırdı.",
    "Birkaç gündür yağmur yağıyor, evde kalmak çok rahatlatıcı.",
    "Sonunda hayal ettiğim tatil yerini buldum, yakın zamanda oraya gitmeyi düşünüyorum.",
    "Bugün çok güzel bir yürüyüş rotası keşfettim.",
    "Yeni aldığım kitabı sabah kahvemle birlikte okumaya başladım.",
    "Bugün biraz sinemaya gitmek istiyorum, iyi bir film bulmalıyım.",
    "Akşamları evde rahatlamayı seviyorum, bazen müzik dinlerim.",
    "Bugün biraz alışveriş yapmayı düşünüyorum.",
    "Yeni aldığım bisikleti bugün denemek için dışarı çıkacağım.",
    "Çalışma odamda düzenlemeler yapıyorum, daha verimli olmak istiyorum.",
    "Arkadaşım bana çok güzel bir hediye aldı, çok mutluyum.",
    "Spor salonuna başladım ve çok keyif alıyorum.",
    "Dışarıda yürüyüş yaparken çok güzel manzaralar gördüm.",
    "Bir kitapçıya uğrayıp yeni kitaplar almayı düşünüyorum.",
    "Çok eğlenceli bir oyun oynadım, vakit hızlı geçti.",
    "Bugün gerçekten çok verimli bir gün oldu.",
    "Herkesle birlikte hafta sonu pikniğe gitmek çok güzel olacak.",
    "Bir süreliğine sosyal medyadan uzak durmaya karar verdim.",
    "Gün doğumunu izlemek için sabah erken kalktım, çok huzur vericiydi.",
    "Yeni keşfettiğim bir müzik grubu var, çok seviyorum.",
    "Çalışmaya başlamadan önce biraz meditasyon yapmayı düşünüyorum.",
    "Bugün dışarıda birkaç saat geçireceğim, biraz hava almak istiyorum.",
    "Kendime bir gün izin verip tamamen rahatlamayı düşünüyorum.",
    "Köpeğimle birlikte sahile gitmeyi çok seviyorum.",
    "Yeni aldığım müzik çalarını çok beğendim, uzun süre dinledim.",
    "Bu akşam arkadaşlarımla buluşacağım, çok eğlenceli geçecek.",
    "Yavaşça kışa hazırlanıyorum, sıcak içecekler ve kitaplar çok keyifli.",
    "Birkaç gün içinde çok yoğun bir seyahate çıkacağım, hazırlıklar yapıyorum.",
    "Bugün biraz daha erken uyanıp güne başladım, çok enerjik hissediyorum.",
    "Birkaç gündür sağlıklı yemekler yapmaya başladım, kendimi daha iyi hissediyorum.",
    "Bugün çok eğlenceli bir etkinlik var, sabırsızlanıyorum.",
    "Akşam çayı içmeyi seviyorum, özellikle soğuk günlerde.",
    "Yeni bir hobim var, çok keyif alıyorum.",
    "Hafta sonu için bir tatil planım var, hazır olmaya çalışıyorum.",
    "Çalışma alanımda birkaç değişiklik yaparak daha verimli hale getirdim.",
    "Sonunda istediğim bir etkinliğe katıldım, çok eğlendim.",
    "Bugün biraz alışveriş yapacağım, birkaç eksik şeyim var.",
    "Yeni aldığım ayakkabılar çok rahat, dışarıda uzun süre yürüdüm.",
    "Bugün biraz spor yaparak güne başlamayı düşünüyorum.",
    "Birkaç arkadaşımın doğum günü var, onlara sürpriz yapacağım.",
    "Hafta sonu için planlarım var, çok heyecanlıyım.",
    "Bugün akşam yemeği için değişik bir tarif deneyeceğim.",
    "Kendime yeni bir hobi edindim, çok keyifli.",
    "Yeni bir etkinlik keşfettim, çok eğlenceli olacak gibi.",
    "Bir süreliğine dijital cihazlardan uzak durmaya karar verdim.",
    "Çok güzel bir yürüyüş yaparak doğayla iç içe oldum.",
    "Bugün biraz yaz tatili planı yapmayı düşünüyorum.",
    "Evde vakit geçirmek bazen çok rahatlatıcı olabiliyor.",
    "Akşamları genellikle sessiz bir ortamda film izlemeyi tercih ederim.",
    "Bugün kendime bir tatil günü verdim, dinleniyorum.",
    "Kendimi iyi hissetmek için spor yapmaya karar verdim.",
    "Birkaç gün boyunca kitap okumayı planlıyorum.",
    "Sonunda çok istediğim bir kursa kaydoldum, çok heyecanlıyım.",
    "Bugün biraz farklı bir tarif denemek istiyorum.",
    "Bir etkinlik için hazırlık yapıyorum, çok eğlenceli geçecek.",
    "Gün boyunca birçok işimi hallettim, şimdi biraz dinlenmeye ihtiyacım var.",
    "Köpeğimle birlikte çok güzel bir gün geçirdik, bolca eğlendik."
]

# %% metin temizleme ve preprocessing: tokenization, padding, label encoding

# tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts) # metinler uzerindeki kelimeleri frekanslarini ogren
total_words = len(tokenizer.word_index) + 1 # toplam kelime sayisi

# n-gram dizileri olustur ve padding uygula
input_sequences = []
for text in texts:
    # metinleri kelime indekslerine cevir
    token_list = tokenizer.texts_to_sequences([text])[0]
    
    # her metin icin n-gram dizisi olusturalim
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)
    
# en uzun diziyi bulalim, tum dizileri ayni uzunluga getirelim
max_sequence_length = max(len(x) for x in input_sequences)

# dizilere padding islemi uygula, hepsinin ayni uzunlukta olmasini sagla
input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_length, padding="pre")

# X (girdi) ve y (hedef degisken)
X = input_sequences[:,:-1]
y = input_sequences[:,-1]

y = tf.keras.utils.to_categorical(y, num_classes = total_words) # one hot encoding

# %% LSTM modeli olustur, compile, train ve evaluate

model = Sequential()

# embedding
model.add(Embedding(total_words, 50, input_length=X.shape[1]))

# lstm
model.add(LSTM(100, return_sequences=False))

# output
model.add(Dense(total_words, activation="softmax"))

# model compile
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# model training
model.fit(X,y, epochs=100, verbose=1)

# %% model prediction 

def generate_text(seed_text, next_words):

    for _ in range(next_words):
        
        # girdi metnini sayisal verilere donustur
        token_list= tokenizer.texts_to_sequences([seed_text])[0]
        
        # padding
        token_list = pad_sequences([token_list], maxlen=max_sequence_length-1, padding="pre")
        
        # prediction
        predicted_probabilities = model.predict(token_list, verbose = 0)
        
        # en yuksek olasiliga sahip kelimenin indexini bul
        predicted_word_index = np.argmax(predicted_probabilities, axis = -1)
        
        # tokenizer ile kelime index inden asil kelimeyi bul
        predicted_word = tokenizer.index_word[predicted_word_index[0]]
        
        # tahmin edilen kelimeyi seed_text e ekleyelim
        seed_text = seed_text + " " + predicted_word
    
    return seed_text

seed_text = "Bu hafta sonu"
print(generate_text(seed_text, 1))























