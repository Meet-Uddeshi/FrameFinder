import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { Home } from './pages/Home';
import { VideoTable } from './pages/VideoTable';
import { SearchPage } from './pages/SearchPage';

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/videos" element={<VideoTable />} />
        <Route path="/search/:videoId" element={<SearchPage />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;