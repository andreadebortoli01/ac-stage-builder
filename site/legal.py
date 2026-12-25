"""texts of the page "privacy, security and terms" (docs/privacy.html and one for each language), used by site/build.py.
A section is (id, title, parts); a part is a paragraph, or a list of points. {name} is a link of LINKS. Whoever changes what the program
asks to the internet, or what the site keeps, changes these texts and DATE too."""
DATE = '2026-12-24'
GIT = 'https://github.com/andreadebortoli01/ac-stage-builder'
_a = lambda u, t: '<a href="%s">%s</a>' % (u, t)
LINKS = dict(
    ghp=_a('https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement', 'GitHub General Privacy Statement'),
    issues=_a(GIT + '/issues', 'GitHub Issues'), report=_a(GIT + '/security/advisories/new', 'GitHub Security'), releases=_a(GIT + '/releases', 'Releases'),
    actions=_a(GIT + '/actions', 'GitHub Actions'), license=_a(GIT + '/blob/main/LICENSE', 'LICENSE'), me=_a('https://github.com/andreadebortoli01', 'github.com/andreadebortoli01'),
    garante=_a('https://www.garanteprivacy.it', 'garanteprivacy.it'), osmfix=_a('https://www.openstreetmap.org/fixthemap', 'openstreetmap.org/fixthemap'),
    osmf=_a('https://osmfoundation.org/wiki/Privacy_Policy', 'OpenStreetMap Foundation'),
    hash='<code>Get-FileHash AC-Stage-Builder-Setup.exe</code>', work='<code>%LOCALAPPDATA%\\Programs\\AC Stage Builder\\work</code>')

L = {}
L['it'] = dict(
    title='Privacy, sicurezza e condizioni', short='Privacy e sicurezza', upd='Aggiornata il {d}.', near='Cosa fa il programma con i tuoi dati e come controllare il file',
    lead='Il sito non usa cookie né statistiche. Il programma non ha account e non manda nulla a chi lo ha scritto. Per disegnare le strade, però, deve chiedere i dati ad alcuni servizi di mappe: qui trovi quali.',
    sec=(('site', 'Il sito', (
            'Non ci sono cookie, statistiche, pubblicità o contenuti caricati da altri siti. Anche i caratteri e le immagini stanno qui.',
            'Se scegli una lingua dal menu, il browser la ricorda sul tuo dispositivo (<code>localStorage</code>, voce <code>lang</code>). Non viene inviata a nessuno e la cancelli insieme ai dati del sito nel browser. Serve solo a questo, quindi non c\'è un banner da accettare.',
            'Le pagine e l\'installer sono ospitati da GitHub, che per farli funzionare in sicurezza registra gli indirizzi IP dei visitatori. Lo fa per conto proprio: {ghp}. L\'autore del sito non vede quegli indirizzi.')),
         ('program', 'Il programma', (
            'Non c\'è registrazione, non ci sono statistiche d\'uso e gli aggiornamenti non vengono cercati da soli. Ogni servizio qui sotto riceve però il tuo indirizzo IP, come qualsiasi sito che visiti, insieme al nome del programma e a quello che serve per rispondere:',
            ['<b>Mappa della finestra:</b> OpenStreetMap, OpenTopoMap ed EOX ricevono la zona che stai guardando. unpkg fornisce Leaflet, il componente della mappa.',
             '<b>Ricerca e nomi dei luoghi:</b> Nominatim, della {osmf}, riceve il testo che cerchi e i punti che segni.',
             '<b>Percorso e quote dell\'anteprima:</b> OSRM e Open Topo Data ricevono i punti del percorso; per l\'anteprima 3D Open Topo Data riceve anche una griglia di punti attorno.',
             '<b>Costruzione della pista:</b> Overpass, TINITALY (INGV), EOX e gli archivi di Copernicus e Meta su Amazon Web Services ricevono la zona da scaricare; in Veneto e in Trentino anche i geoportali della Regione del Veneto e della Provincia autonoma di Trento. ambientCG fornisce le immagini del terreno.'],
            'La finestra usa Microsoft Edge WebView2, che fa parte di Windows e segue le tue impostazioni di privacy di Windows.')),
         ('files', 'Cosa resta sul tuo computer', (
            'Percorsi, dati scaricati, registri e piste restano in {work}, se non hai cambiato cartella. Le piste installate stanno anche nella cartella di Assetto Corsa.',
            'La disinstallazione toglie il programma ma lascia la cartella <code>work</code> e le piste, così non perdi il lavoro. Per togliere tutto, cancellale a mano.',
            'Prima di condividere una pista controlla da dove parte: chi la riceve vede luogo, nome e strade. Se hai fatto partire il percorso da casa tua, sposta la partenza.')),
         ('security', 'Sicurezza', (
            ['Scarica l\'installer solo da questo sito o da {releases}.',
             'L\'installer è costruito da {actions} a partire dal codice pubblico, e il registro di ogni costruzione è visibile finché GitHub lo conserva.',
             'Il programma non ha una firma digitale, quindi Windows può mostrare un avviso. Per controllare il file apri PowerShell nella cartella dei download, scrivi {hash} e confronta il risultato con il codice SHA-256 accanto al file in {releases}.',
             'Non chiede permessi di amministratore. La sua finestra parla con un piccolo server interno raggiungibile solo dal tuo computer.',
             'Non si aggiorna da solo: le correzioni arrivano con le nuove versioni in {releases}.'],
            'Hai trovato un problema di sicurezza? Segnalalo in privato da {report}, non in una discussione pubblica. Serve un account GitHub.')),
         ('terms', 'Condizioni d\'uso', (
            ['Il programma è gratuito e puoi usarlo per creare piste per uso personale. Per ridistribuirlo o usarlo a scopo commerciale serve il permesso scritto dell\'autore: {license}.',
             'Le piste puoi condividerle, non venderle, insieme al loro file <code>ATTRIBUTION.txt</code>: contengono dati e foto satellitari di altri, con le loro licenze.',
             'Il programma è fornito così com\'è, senza garanzie, nei limiti previsti dalla legge.',
             'Le piste sono fatte per un videogioco. Misure, curve e pendenze possono essere sbagliate: non usarle per orientarti o per decidere come guidare. Sulla strada vera valgono il codice e i limiti.'],
            'Assetto Corsa è un marchio di Kunos Simulazioni. Questo progetto è indipendente e non è approvato né sostenuto da Kunos.')),
         ('places', 'Case e luoghi reali', (
            'Strade e piante delle case vengono da OpenStreetMap, che è pubblica. Facciate, colori e finestre sono inventati e le foto satellitari non sono abbastanza dettagliate da mostrare persone o targhe.',
            'Se un dato della mappa è sbagliato puoi segnalarlo a {osmfix}. Se un\'immagine di questo sito ti crea un problema, scrivi con i contatti qui sotto.')),
         ('contact', 'Contatti e diritti', (
            'Sito e programma sono di Andrea De Bortoli, {me}. Per domande e richieste, anche sulla privacy, usa {issues}. Quello che scrivi lì è pubblico: non metterci dati personali.',
            'L\'autore non conserva archivi di visitatori o utenti. Se scrivi su GitHub, vede il tuo nome utente e il messaggio, che usa solo per risponderti. Puoi modificarlo quando vuoi e puoi chiedere accesso, correzione o cancellazione dei tuoi dati. Se pensi che non siano trattati bene puoi rivolgerti al Garante per la protezione dei dati personali, {garante}, o all\'autorità del tuo Paese.'))))
L['en'] = dict(
    title='Privacy, security and terms', short='Privacy and security', upd='Updated on {d}.', near='What the program does with your data, and how to check the file',
    lead='The site has no cookies and no analytics. The program has no accounts and sends nothing to its author. To draw the roads, though, it has to ask some map services for data: this page says which ones.',
    sec=(('site', 'The site', (
            'There are no cookies, analytics, ads or content loaded from other sites. Fonts and pictures are stored here too.',
            'If you pick a language from the menu, your browser remembers it on your device (<code>localStorage</code>, entry <code>lang</code>). It is not sent to anyone, and you delete it by clearing the site data in your browser. It does nothing else, so there is no banner to accept.',
            'The pages and the installer are hosted by GitHub, which logs visitors\' IP addresses to run the service safely. It does so on its own account: {ghp}. The author of the site cannot see those addresses.')),
         ('program', 'The program', (
            'There is no sign-up, no usage statistics and no automatic check for updates. Each service below does receive your IP address, like any site you visit, with the name of the program and what it needs to answer:',
            ['<b>Map in the window:</b> OpenStreetMap, OpenTopoMap and EOX receive the area you are looking at. unpkg provides Leaflet, the map component.',
             '<b>Search and place names:</b> Nominatim, run by the {osmf}, receives the text you search for and the points you mark.',
             '<b>Route and preview heights:</b> OSRM and Open Topo Data receive the points of the route; for the 3D preview Open Topo Data also receives a grid of points around it.',
             '<b>Building the track:</b> Overpass, TINITALY (INGV), EOX and the Copernicus and Meta archives on Amazon Web Services receive the area to download; in Veneto and Trentino so do the map servers of the Veneto Region and of the Autonomous Province of Trento. ambientCG provides the ground textures.'],
            'The window uses Microsoft Edge WebView2, which is part of Windows and follows your Windows privacy settings.')),
         ('files', 'What stays on your computer', (
            'Routes, downloaded data, logs and tracks stay in {work}, unless you chose another folder. Installed tracks are also in the Assetto Corsa folder.',
            'Uninstalling removes the program but leaves the <code>work</code> folder and the tracks, so you do not lose your work. To remove everything, delete them by hand.',
            'Before you share a track, check where it starts: whoever gets it can see the place, the name and the roads. If the route starts at your home, move the start.')),
         ('security', 'Security', (
            ['Download the installer only from this site or from {releases}.',
             'The installer is built by {actions} from the public code, and the log of each build is visible for as long as GitHub keeps it.',
             'The program has no digital signature, so Windows may show a warning. To check the file, open PowerShell in your downloads folder, type {hash} and compare the result with the SHA-256 code next to the file in {releases}.',
             'It does not ask for administrator rights. Its window talks to a small internal server that only your computer can reach.',
             'It does not update itself: fixes come with the new versions in {releases}.'],
            'Found a security problem? Report it privately through {report}, not in a public discussion. You need a GitHub account.')),
         ('terms', 'Terms of use', (
            ['The program is free and you can use it to build tracks for personal use. Redistribution or commercial use needs the author\'s written permission: {license}.',
             'You can share the tracks, but not sell them, together with their <code>ATTRIBUTION.txt</code> file: they contain data and satellite photos by others, under their own licences.',
             'The program is provided as it is, without warranties, as far as the law allows.',
             'The tracks are made for a video game. Lengths, bends and gradients can be wrong: do not use them to find your way or to decide how to drive. On the real road, traffic law and speed limits apply.'],
            'Assetto Corsa is a trademark of Kunos Simulazioni. This project is independent and is not approved or supported by Kunos.')),
         ('places', 'Real houses and places', (
            'Roads and house outlines come from OpenStreetMap, which is public. Walls, colours and windows are made up, and the satellite photos are not detailed enough to show people or number plates.',
            'If something on the map is wrong, you can report it at {osmfix}. If a picture on this site is a problem for you, get in touch as described below.')),
         ('contact', 'Contact and rights', (
            'The site and the program are by Andrea De Bortoli, {me}. For questions and requests, privacy included, use {issues}. What you write there is public, so leave personal data out.',
            'The author keeps no records of visitors or users. If you write on GitHub, the author sees your user name and message, and uses them only to reply. You can edit the message at any time, and you can ask to access, correct or delete your data. If you think it is not handled properly you can contact the Italian data protection authority, {garante}, or the one in your country.'))))
L['de'] = dict(
    title='Datenschutz, Sicherheit und Bedingungen', short='Datenschutz und Sicherheit', upd='Stand: {d}.', near='Was das Programm mit deinen Daten macht und wie du die Datei prüfst',
    lead='Die Website nutzt weder Cookies noch Statistiken. Das Programm hat keine Konten und sendet nichts an seinen Autor. Um die Straßen zu zeichnen, muss es aber Daten bei einigen Kartendiensten abrufen. Hier steht, bei welchen.',
    sec=(('site', 'Die Website', (
            'Es gibt keine Cookies, keine Statistiken, keine Werbung und keine Inhalte von anderen Websites. Auch Schriften und Bilder liegen hier.',
            'Wenn du im Menü eine Sprache wählst, merkt sich dein Browser sie auf deinem Gerät (<code>localStorage</code>, Eintrag <code>lang</code>). Sie wird an niemanden gesendet, und du löschst sie mit den Websitedaten im Browser. Mehr passiert nicht, deshalb gibt es kein Banner.',
            'Die Seiten und das Installationsprogramm liegen bei GitHub. GitHub protokolliert die IP-Adressen der Besucher, um den Dienst sicher zu betreiben, und zwar in eigener Verantwortung: {ghp}. Der Autor der Website sieht diese Adressen nicht.')),
         ('program', 'Das Programm', (
            'Es gibt keine Anmeldung, keine Nutzungsstatistik und keine automatische Suche nach Updates. Jeder der folgenden Dienste erhält aber deine IP-Adresse, wie jede Website, die du besuchst, dazu den Namen des Programms und das, was er für die Antwort braucht:',
            ['<b>Karte im Fenster:</b> OpenStreetMap, OpenTopoMap und EOX erhalten den Ausschnitt, den du ansiehst. unpkg liefert Leaflet, die Kartenkomponente.',
             '<b>Suche und Ortsnamen:</b> Nominatim, betrieben von der {osmf}, erhält deinen Suchtext und die Punkte, die du setzt.',
             '<b>Route und Höhen der Vorschau:</b> OSRM und Open Topo Data erhalten die Punkte der Route; für die 3D-Vorschau erhält Open Topo Data auch ein Punktraster der Umgebung.',
             '<b>Bau der Strecke:</b> Overpass, TINITALY (INGV), EOX und die Archive von Copernicus und Meta bei Amazon Web Services erhalten das Gebiet, das geladen wird; in Venetien und im Trentino auch die Kartenserver der Region Venetien und der Autonomen Provinz Trient. ambientCG liefert die Bodentexturen.'],
            'Das Fenster nutzt Microsoft Edge WebView2, einen Teil von Windows. Dafür gelten deine Datenschutzeinstellungen in Windows.')),
         ('files', 'Was auf deinem Computer bleibt', (
            'Routen, geladene Daten, Protokolle und Strecken bleiben in {work}, wenn du keinen anderen Ordner gewählt hast. Installierte Strecken liegen auch im Ordner von Assetto Corsa.',
            'Die Deinstallation entfernt das Programm, lässt aber den Ordner <code>work</code> und die Strecken stehen, damit deine Arbeit nicht verloren geht. Willst du alles entfernen, lösche sie von Hand.',
            'Prüfe vor dem Teilen, wo eine Strecke beginnt: Wer sie bekommt, sieht Ort, Namen und Straßen. Beginnt die Route bei dir zu Hause, verlege den Start.')),
         ('security', 'Sicherheit', (
            ['Lade das Installationsprogramm nur von dieser Website oder unter {releases} herunter.',
             'Es wird von {actions} aus dem öffentlichen Code gebaut. Das Protokoll jedes Baus ist einsehbar, solange GitHub es aufbewahrt.',
             'Das Programm hat keine digitale Signatur, deshalb kann Windows warnen. Um die Datei zu prüfen, öffne PowerShell im Download-Ordner, gib {hash} ein und vergleiche das Ergebnis mit dem SHA-256-Code neben der Datei unter {releases}.',
             'Es verlangt keine Administratorrechte. Sein Fenster spricht mit einem kleinen internen Server, den nur dein Computer erreicht.',
             'Es aktualisiert sich nicht selbst: Korrekturen kommen mit neuen Versionen unter {releases}.'],
            'Hast du ein Sicherheitsproblem gefunden? Melde es vertraulich über {report}, nicht in einer öffentlichen Diskussion. Dafür brauchst du ein GitHub-Konto.')),
         ('terms', 'Nutzungsbedingungen', (
            ['Das Programm ist kostenlos, und du darfst damit Strecken für den persönlichen Gebrauch bauen. Weitergabe des Programms oder kommerzielle Nutzung brauchen die schriftliche Erlaubnis des Autors: {license}.',
             'Strecken darfst du teilen, aber nicht verkaufen, und zwar mit ihrer Datei <code>ATTRIBUTION.txt</code>: Sie enthalten Daten und Satellitenfotos anderer unter deren Lizenzen.',
             'Das Programm wird ohne Gewähr bereitgestellt, soweit das Gesetz es zulässt.',
             'Die Strecken sind für ein Videospiel gemacht. Längen, Kurven und Steigungen können falsch sein: Nutze sie nicht zur Orientierung oder als Maßstab für deine Fahrweise. Auf der echten Straße gelten Verkehrsregeln und Tempolimits.'],
            'Assetto Corsa ist eine Marke von Kunos Simulazioni. Dieses Projekt ist unabhängig und wird von Kunos weder genehmigt noch unterstützt.')),
         ('places', 'Echte Häuser und Orte', (
            'Straßen und Hausgrundrisse stammen aus OpenStreetMap und sind öffentlich. Fassaden, Farben und Fenster sind erfunden, und die Satellitenfotos sind zu grob, um Menschen oder Kennzeichen zu zeigen.',
            'Fehler in der Karte kannst du unter {osmfix} melden. Wenn ein Bild auf dieser Website für dich ein Problem ist, melde dich über den Kontakt unten.')),
         ('contact', 'Kontakt und Rechte', (
            'Website und Programm sind von Andrea De Bortoli, {me}. Für Fragen und Anliegen, auch zum Datenschutz, nutze {issues}. Was du dort schreibst, ist öffentlich: Lass persönliche Daten weg.',
            'Der Autor führt keine Aufzeichnungen über Besucher oder Nutzer. Schreibst du auf GitHub, sieht er deinen Benutzernamen und die Nachricht und nutzt sie nur für die Antwort. Du kannst sie jederzeit bearbeiten und Auskunft, Berichtigung oder Löschung deiner Daten verlangen. Bei Beschwerden kannst du dich an die italienische Datenschutzbehörde, {garante}, oder an die Behörde deines Landes wenden.'))))
L['fr'] = dict(
    title='Confidentialité, sécurité et conditions', short='Confidentialité et sécurité', upd='Mise à jour : {d}.', near='Ce que le programme fait de vos données et comment vérifier le fichier',
    lead="Le site n'utilise ni cookies ni statistiques. Le programme n'a pas de comptes et n'envoie rien à son auteur. Pour dessiner les routes, il doit toutefois demander des données à des services de cartographie : cette page indique lesquels.",
    sec=(('site', 'Le site', (
            "Il n'y a ni cookies, ni statistiques, ni publicité, ni contenu chargé depuis d'autres sites. Les polices et les images sont hébergées ici aussi.",
            "Si vous choisissez une langue dans le menu, votre navigateur la retient sur votre appareil (<code>localStorage</code>, entrée <code>lang</code>). Elle n'est envoyée à personne et vous l'effacez avec les données du site dans le navigateur. Elle ne sert à rien d'autre, il n'y a donc pas de bandeau à accepter.",
            "Les pages et l'installateur sont hébergés par GitHub, qui enregistre les adresses IP des visiteurs pour assurer la sécurité du service. Il le fait pour son propre compte : {ghp}. L'auteur du site ne voit pas ces adresses.")),
         ('program', 'Le programme', (
            "Il n'y a ni inscription, ni statistiques d'utilisation, ni recherche automatique de mises à jour. Chaque service ci-dessous reçoit cependant votre adresse IP, comme tout site que vous visitez, avec le nom du programme et ce qu'il lui faut pour répondre :",
            ["<b>Carte de la fenêtre :</b> OpenStreetMap, OpenTopoMap et EOX reçoivent la zone que vous regardez. unpkg fournit Leaflet, le composant de la carte.",
             "<b>Recherche et noms de lieux :</b> Nominatim, géré par l'{osmf}, reçoit le texte recherché et les points que vous placez.",
             "<b>Itinéraire et altitudes de l'aperçu :</b> OSRM et Open Topo Data reçoivent les points du parcours ; pour l'aperçu 3D, Open Topo Data reçoit aussi une grille de points autour.",
             "<b>Construction de la piste :</b> Overpass, TINITALY (INGV), EOX et les archives de Copernicus et de Meta sur Amazon Web Services reçoivent la zone à télécharger ; en Vénétie et dans le Trentin, les géoportails de la Région de Vénétie et de la Province autonome de Trente aussi. ambientCG fournit les textures du sol."],
            "La fenêtre utilise Microsoft Edge WebView2, qui fait partie de Windows et suit vos réglages de confidentialité Windows.")),
         ('files', 'Ce qui reste sur votre ordinateur', (
            "Parcours, données téléchargées, journaux et pistes restent dans {work}, sauf si vous avez choisi un autre dossier. Les pistes installées se trouvent aussi dans le dossier d'Assetto Corsa.",
            "La désinstallation retire le programme mais laisse le dossier <code>work</code> et les pistes, pour ne pas perdre votre travail. Pour tout retirer, supprimez-les à la main.",
            "Avant de partager une piste, vérifiez d'où elle part : la personne qui la reçoit voit le lieu, le nom et les routes. Si le parcours part de chez vous, déplacez le départ.")),
         ('security', 'Sécurité', (
            ["Téléchargez l'installateur uniquement depuis ce site ou depuis {releases}.",
             "L'installateur est construit par {actions} à partir du code public, et le journal de chaque construction reste visible tant que GitHub le conserve.",
             "Le programme n'a pas de signature numérique, Windows peut donc afficher un avertissement. Pour vérifier le fichier, ouvrez PowerShell dans le dossier des téléchargements, tapez {hash} et comparez le résultat avec le code SHA-256 à côté du fichier dans {releases}.",
             "Il ne demande pas de droits d'administrateur. Sa fenêtre communique avec un petit serveur interne accessible uniquement depuis votre ordinateur.",
             "Il ne se met pas à jour tout seul : les corrections arrivent avec les nouvelles versions dans {releases}."],
            "Vous avez trouvé un problème de sécurité ? Signalez-le en privé via {report}, pas dans une discussion publique. Il faut un compte GitHub.")),
         ('terms', "Conditions d'utilisation", (
            ["Le programme est gratuit et vous pouvez l'utiliser pour créer des pistes à usage personnel. Sa redistribution ou un usage commercial demandent l'accord écrit de l'auteur : {license}.",
             "Vous pouvez partager les pistes, mais pas les vendre, avec leur fichier <code>ATTRIBUTION.txt</code> : elles contiennent des données et des photos satellite de tiers, sous leurs propres licences.",
             "Le programme est fourni tel quel, sans garantie, dans les limites prévues par la loi.",
             "Les pistes sont faites pour un jeu vidéo. Longueurs, virages et pentes peuvent être faux : ne vous en servez pas pour vous orienter ou pour décider comment conduire. Sur la vraie route, le code et les limitations s'appliquent."],
            "Assetto Corsa est une marque de Kunos Simulazioni. Ce projet est indépendant et n'est ni approuvé ni soutenu par Kunos.")),
         ('places', 'Maisons et lieux réels', (
            "Les routes et les plans des maisons viennent d'OpenStreetMap, qui est public. Façades, couleurs et fenêtres sont inventées, et les photos satellite ne sont pas assez précises pour montrer des personnes ou des plaques.",
            "Si une donnée de la carte est fausse, vous pouvez la signaler sur {osmfix}. Si une image de ce site vous pose problème, écrivez via les contacts ci-dessous.")),
         ('contact', 'Contact et droits', (
            "Le site et le programme sont d'Andrea De Bortoli, {me}. Pour toute question ou demande, y compris sur la confidentialité, utilisez {issues}. Ce que vous y écrivez est public : n'y mettez pas de données personnelles.",
            "L'auteur ne conserve aucun fichier de visiteurs ou d'utilisateurs. Si vous écrivez sur GitHub, l'auteur voit votre nom d'utilisateur et votre message, et ne s'en sert que pour répondre. Vous pouvez modifier le message à tout moment et demander l'accès, la rectification ou l'effacement de vos données. En cas de désaccord, vous pouvez saisir l'autorité italienne de protection des données, {garante}, ou celle de votre pays."))))
L['es'] = dict(
    title='Privacidad, seguridad y condiciones', short='Privacidad y seguridad', upd='Actualizada el {d}.', near='Qué hace el programa con tus datos y cómo comprobar el archivo',
    lead='El sitio no usa cookies ni estadísticas. El programa no tiene cuentas y no envía nada a su autor. Para dibujar las carreteras, eso sí, tiene que pedir datos a algunos servicios de mapas: aquí se indica cuáles.',
    sec=(('site', 'El sitio', (
            'No hay cookies, estadísticas, publicidad ni contenido cargado desde otros sitios. Las fuentes y las imágenes también están aquí.',
            'Si eliges un idioma en el menú, el navegador lo recuerda en tu dispositivo (<code>localStorage</code>, entrada <code>lang</code>). No se envía a nadie y lo borras junto con los datos del sitio en el navegador. No sirve para nada más, así que no hay ningún aviso que aceptar.',
            'Las páginas y el instalador están alojados en GitHub, que registra las direcciones IP de los visitantes para que el servicio funcione con seguridad. Lo hace por cuenta propia: {ghp}. El autor del sitio no ve esas direcciones.')),
         ('program', 'El programa', (
            'No hay registro, ni estadísticas de uso, ni búsqueda automática de actualizaciones. Aun así, cada servicio de esta lista recibe tu dirección IP, como cualquier sitio que visitas, junto con el nombre del programa y lo que necesita para responder:',
            ['<b>Mapa de la ventana:</b> OpenStreetMap, OpenTopoMap y EOX reciben la zona que estás viendo. unpkg proporciona Leaflet, el componente del mapa.',
             '<b>Búsqueda y nombres de lugares:</b> Nominatim, de la {osmf}, recibe el texto que buscas y los puntos que marcas.',
             '<b>Ruta y alturas de la vista previa:</b> OSRM y Open Topo Data reciben los puntos del recorrido; para la vista previa 3D, Open Topo Data recibe también una cuadrícula de puntos alrededor.',
             '<b>Construcción de la pista:</b> Overpass, TINITALY (INGV), EOX y los archivos de Copernicus y Meta en Amazon Web Services reciben la zona que se descarga; en el Véneto y el Trentino, también los geoportales de la Región del Véneto y de la Provincia autónoma de Trento. ambientCG proporciona las texturas del terreno.'],
            'La ventana usa Microsoft Edge WebView2, que forma parte de Windows y sigue tus ajustes de privacidad de Windows.')),
         ('files', 'Qué queda en tu ordenador', (
            'Recorridos, datos descargados, registros y pistas se quedan en {work}, salvo que hayas elegido otra carpeta. Las pistas instaladas están también en la carpeta de Assetto Corsa.',
            'Al desinstalar se quita el programa, pero quedan la carpeta <code>work</code> y las pistas, para que no pierdas tu trabajo. Para quitarlo todo, bórralas a mano.',
            'Antes de compartir una pista, comprueba dónde empieza: quien la recibe ve el lugar, el nombre y las carreteras. Si el recorrido sale de tu casa, mueve la salida.')),
         ('security', 'Seguridad', (
            ['Descarga el instalador solo desde este sitio o desde {releases}.',
             'El instalador lo construye {actions} a partir del código público, y el registro de cada construcción se puede ver mientras GitHub lo conserve.',
             'El programa no tiene firma digital, así que Windows puede mostrar un aviso. Para comprobar el archivo, abre PowerShell en la carpeta de descargas, escribe {hash} y compara el resultado con el código SHA-256 que aparece junto al archivo en {releases}.',
             'No pide permisos de administrador. Su ventana habla con un pequeño servidor interno al que solo llega tu ordenador.',
             'No se actualiza solo: las correcciones llegan con las nuevas versiones en {releases}.'],
            '¿Has encontrado un problema de seguridad? Avisa en privado desde {report}, no en una conversación pública. Hace falta una cuenta de GitHub.')),
         ('terms', 'Condiciones de uso', (
            ['El programa es gratuito y puedes usarlo para crear pistas de uso personal. Para redistribuirlo o darle un uso comercial hace falta el permiso escrito del autor: {license}.',
             'Puedes compartir las pistas, pero no venderlas, junto con su archivo <code>ATTRIBUTION.txt</code>: contienen datos y fotos de satélite de terceros, con sus propias licencias.',
             'El programa se ofrece tal cual, sin garantías, dentro de lo que permite la ley.',
             'Las pistas están hechas para un videojuego. Longitudes, curvas y pendientes pueden estar mal: no las uses para orientarte ni para decidir cómo conducir. En la carretera real mandan las normas y los límites de velocidad.'],
            'Assetto Corsa es una marca de Kunos Simulazioni. Este proyecto es independiente y no cuenta con la aprobación ni el apoyo de Kunos.')),
         ('places', 'Casas y lugares reales', (
            'Las carreteras y las plantas de las casas vienen de OpenStreetMap, que es público. Fachadas, colores y ventanas son inventados, y las fotos de satélite no tienen detalle suficiente para mostrar personas o matrículas.',
            'Si un dato del mapa está mal, puedes avisar en {osmfix}. Si una imagen de este sitio te supone un problema, escribe por el contacto de abajo.')),
         ('contact', 'Contacto y derechos', (
            'El sitio y el programa son de Andrea De Bortoli, {me}. Para preguntas y solicitudes, también sobre privacidad, usa {issues}. Lo que escribas allí es público: no pongas datos personales.',
            'El autor no guarda registros de visitantes ni de usuarios. Si escribes en GitHub, ve tu nombre de usuario y el mensaje, y solo los usa para responderte. Puedes editar el mensaje cuando quieras y pedir el acceso, la corrección o el borrado de tus datos. Si crees que no se tratan bien, puedes acudir a la autoridad italiana de protección de datos, {garante}, o a la de tu país.'))))


def body(l):
    """the <main> of the page in one language"""
    t = L[l]; f = lambda s: s.format(**LINKS); d = '<time datetime="%s">%s</time>' % (DATE, DATE if l == 'en' else '.'.join(DATE.split('-')[::-1]) if l == 'de' else '/'.join(DATE.split('-')[::-1]))
    part = lambda p: '<ul>%s</ul>' % ''.join('<li>%s</li>' % f(q) for q in p) if isinstance(p, list) else '<p>%s</p>' % f(p)
    return ('<main class="in legal" id="stages"><h1>%s</h1><p class="lead">%s</p><p class="cap">%s</p>\n<div class="lg"><nav aria-label="%s">%s</nav><div>\n%s\n</div></div></main>' % (
        t['title'], t['lead'], t['upd'].format(d=d), t['title'], ''.join('<a href="#%s">%s</a>' % s[:2] for s in t['sec']),
        '\n'.join('<section id="%s"><h2>%s</h2>%s</section>' % (i, h, ''.join(map(part, ps))) for i, h, ps in t['sec'])))


assert all([s[0] for s in L[l]['sec']] == [s[0] for s in L['en']['sec']] and [[len(p) if isinstance(p, list) else 0 for p in s[2]] for s in L[l]['sec']] == [[len(p) if isinstance(p, list) else 0 for p in s[2]] for s in L['en']['sec']] for l in L)
